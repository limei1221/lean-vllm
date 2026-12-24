"""Gumbel-max sampling: greedy rows, top-k and top-p, and noise fixed by the seed and position."""

import pytest
import torch

from lean_vllm.layers.sampler import apply_top_k_top_p, sample

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_top_k_keeps_each_rows_k_largest():
    x = torch.tensor([3.0, 1.0, 4.0, 2.0]).repeat(4, 1)
    masked = apply_top_k_top_p(x, torch.tensor([1, 3, 0, 4]), None)  # 0 and the vocab size keep the whole row
    assert torch.isfinite(masked).tolist() == [
        [False, False, True, False],
        [True, False, True, True],
        [True] * 4,
        [True] * 4,
    ]


def test_top_p_keeps_the_smallest_set_reaching_p():
    """A token goes only while the mass below it is within 1 - p, so the most likely always stays."""
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05]).repeat(3, 1)
    masked = apply_top_k_top_p(probs.log(), None, torch.tensor([0.75, 0.9, 0.1]))
    assert torch.isfinite(masked).tolist() == [
        [True, True, False, False],
        [True, True, True, False],
        [True, False, False, False],
    ]


def test_top_k_and_top_p_apply_together():
    probs = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
    masked = apply_top_k_top_p(probs.log(), torch.tensor([3]), torch.tensor([0.5]))
    # Top-3 renormalizes to 4/9, 3/9, 2/9; the top 0.5 of that is the first two.
    assert torch.isfinite(masked).tolist() == [[True, True, False, False]]


@pytest.mark.parametrize("device", DEVICES)
class TestSample:
    PROBS = (0.1, 0.5, 0.15, 0.25)

    def draw(self, device, n, temperature=1.0, top_k=None, top_p=None, probs=PROBS, seed=3):
        """n consecutive positions of one request."""
        logits = torch.tensor(probs, device=device).log().repeat(n, 1)
        rows, positions = torch.zeros(n, dtype=torch.int64, device=device), torch.arange(n, device=device)
        one = lambda x, dtype: None if x is None else torch.tensor([x], dtype=dtype, device=device)  # noqa: E731
        return sample(
            logits,
            rows,
            positions,
            one(temperature, torch.float32),
            one(seed, torch.int64),
            one(top_k, torch.int64),
            one(top_p, torch.float32),
        )

    def frequencies(self, tokens):
        return (torch.bincount(tokens, minlength=4) / tokens.numel()).cpu()

    @pytest.mark.parametrize("temperature", [1.0, 0.5])
    def test_tokens_follow_the_softmax(self, device, temperature):
        want = torch.tensor(self.PROBS) ** (1 / temperature)
        got = self.frequencies(self.draw(device, 40000, temperature))
        torch.testing.assert_close(got, want / want.sum(), atol=0.01, rtol=0)

    def test_top_k_then_top_p_cut_the_tail(self, device):
        got = self.frequencies(self.draw(device, 40000, top_k=3, top_p=0.8))
        torch.testing.assert_close(got, torch.tensor([0, 2 / 3, 0, 1 / 3]), atol=0.01, rtol=0)

    def test_a_token_depends_on_its_seed_and_position_not_on_its_batch(self, device):
        torch.manual_seed(0)
        logits = torch.randn(100, 3000, device=device)
        rows, positions = torch.arange(100, device=device) % 7, torch.arange(100, device=device)
        temperatures, seeds = torch.ones(7, device=device), torch.arange(7, device=device) * 2**40
        want = sample(logits.clone(), rows, positions, temperatures, seeds)
        order = torch.randperm(100, device=device)[:30]
        got = sample(logits[order], rows[order], positions[order], temperatures, seeds)
        assert got.tolist() == want[order].tolist()
        assert (sample(logits.clone(), rows, positions, temperatures, seeds + 1) != want).any()
        assert (sample(logits.clone(), rows, positions + 1, temperatures, seeds) != want).any()

    def test_a_greedy_request_among_sampled_ones_takes_the_argmax(self, device):
        logits = torch.randn(64, 3000, device=device)
        rows, positions = torch.arange(64, device=device) % 2, torch.arange(64, device=device)
        temperatures = torch.tensor([0.0, 5.0], device=device)
        for truncation in ((), (torch.tensor([0, 9], device=device), torch.tensor([1.0, 0.9], device=device))):
            got = sample(logits.clone(), rows, positions, temperatures, torch.zeros_like(rows), *truncation)
            assert (got[::2] == logits[::2].argmax(-1)).all() and (got[1::2] != logits[1::2].argmax(-1)).any()
        assert (sample(logits, rows, positions, None, torch.zeros_like(rows)) == logits.argmax(-1)).all()
