"""Gumbel-max sampling with noise that depends only on a request's seed and the token's position.

A request thus samples the same tokens whatever else is in its batch, every rank draws the same noise with no shared
generator state, and verifying drafts gives the tokens that sampling one at a time would.
"""

import torch

_IMPORT_ERROR: ImportError | None = None
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError as e:  # installed by the cuda extra
    _IMPORT_ERROR = e
else:

    @triton.jit
    def gumbel_argmax_kernel(
        logits_ptr,
        logits_stride,
        rows_ptr,
        positions_ptr,
        temperatures_ptr,
        seeds_ptr,
        max_ptr,
        argmax_ptr,
        num_blocks,
        vocab_size,
        SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Take the noisy argmax of one logits row over one block of the vocabulary."""
        logits_row = tl.program_id(0).to(tl.int64)
        block = tl.program_id(1)
        token_ids = block * BLOCK + tl.arange(0, BLOCK)
        mask = token_ids < vocab_size
        logits = tl.load(logits_ptr + logits_row * logits_stride + token_ids, mask=mask, other=float("-inf"))
        logits = logits.to(tl.float32)
        row = tl.load(rows_ptr + logits_row)
        temperature = tl.load(temperatures_ptr + row)
        if temperature > 0:
            if SCALE:
                logits = logits / temperature
            seed = tl.randint(tl.load(seeds_ptr + row), tl.load(positions_ptr + logits_row).to(tl.int32))
            uniform = tl.maximum(tl.rand(seed, token_ids), 4.6566127342e-10)
            # As vLLM: log1p(-u), not log(u), so that the large noise that wins comes from small u, where fp32 is fine.
            logits = tl.where(mask, logits - tl.log(-libdevice.log1p(-uniform)), float("-inf"))
        value, index = tl.max(logits, axis=0, return_indices=True)
        tl.store(max_ptr + logits_row * num_blocks + block, value)
        tl.store(argmax_ptr + logits_row * num_blocks + block, (block * BLOCK + index).to(tl.int64))


def apply_top_k_top_p(logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None) -> torch.Tensor:
    """Mask each row's logits with top-k filtering, then top-p filtering.

    Top-p uses probabilities computed after top-k filtering. A k of 0 disables
    top-k filtering, and a p of 1 disables top-p filtering. Pass None for both
    filters to skip sorting the vocabulary. Update logits in place and return
    the same tensor.
    """
    if k is None and p is None:
        return logits
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    if k is not None:
        vocab_size = logits.size(1)
        k = torch.where(k > 0, k, vocab_size).clamp_max(vocab_size)
        # The k-th largest value is the cutoff; ties with it stay in.
        cutoff = logits_sort.gather(1, (vocab_size - k.long()).unsqueeze(1))
        logits_sort.masked_fill_(logits_sort < cutoff, -float("inf"))
    if p is not None:
        # Remove the least likely tokens whose cumulative probability is at most 1 - p.
        # Always keep the most likely token.
        probs_sum = logits_sort.softmax(dim=-1, dtype=torch.float32).cumsum(dim=-1)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def sample(
    logits: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    temperatures: torch.Tensor | None,
    seeds: torch.Tensor,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample one token per logits row [n, vocab]. May change logits in place.

    rows maps each logits row to its request's entry in temperatures, seeds, top_k and top_p, so these need no copy
    per logits row. A zero temperature makes a request greedy; None for temperatures makes all of them greedy.
    Pass both top_k and top_p, or neither to skip the sort they share.
    """
    if temperatures is None:
        return logits.argmax(dim=-1)
    scale = True  # whether the noise step still has to divide by the temperature
    if top_k is not None and top_p is not None:
        scale = False
        row_temperatures = temperatures[rows]
        divisors = torch.where(row_temperatures > 0, row_temperatures, 1.0)
        logits = apply_top_k_top_p(logits.float().div_(divisors.unsqueeze(1)), top_k[rows], top_p[rows])
    if logits.is_cuda and _IMPORT_ERROR is None:
        return _gumbel_argmax_triton(logits, rows, positions, temperatures, seeds, scale)
    # Materializes the noise, so take a few rows at a time.
    chunks = zip(logits.split(64), rows.split(64), positions.split(64))
    return torch.cat([_gumbel_argmax_torch(*chunk, temperatures, seeds, scale) for chunk in chunks])


def _gumbel_argmax_triton(logits, rows, positions, temperatures, seeds, scale: bool) -> torch.Tensor:
    num_logits, vocab_size = logits.shape
    BLOCK = 1024
    num_blocks = triton.cdiv(vocab_size, BLOCK)
    maxima = torch.empty(num_logits, num_blocks, dtype=torch.float32, device=logits.device)
    argmaxes = torch.empty(num_logits, num_blocks, dtype=torch.int64, device=logits.device)
    gumbel_argmax_kernel[(num_logits, num_blocks)](
        logits,
        logits.stride(0),
        rows,
        positions,
        temperatures,
        seeds,
        maxima,
        argmaxes,
        num_blocks,
        vocab_size,
        SCALE=scale,
        BLOCK=BLOCK,
    )
    return argmaxes.gather(1, maxima.argmax(dim=1, keepdim=True)).squeeze(1)


def _signed(x: int) -> int:
    return x - 2**64 if x >= 2**63 else x


def _mix(x: torch.Tensor) -> torch.Tensor:
    """splitmix64's output function on int64 bit patterns."""
    x = (x ^ ((x >> 30) & (2**34 - 1))) * _signed(0xBF58476D1CE4E5B9)
    x = (x ^ ((x >> 27) & (2**37 - 1))) * _signed(0x94D049BB133111EB)
    return x ^ ((x >> 31) & (2**33 - 1))


def _gumbel_argmax_torch(logits, rows, positions, temperatures, seeds, scale: bool) -> torch.Tensor:
    """What the kernel computes, drawing other noise: the generators differ, so tokens match only in distribution."""
    row_temperatures = temperatures[rows].unsqueeze(1)
    logits = logits.float()
    if scale:
        logits = logits / torch.where(row_temperatures > 0, row_temperatures, 1.0)
    increment = _signed(0x9E3779B97F4A7C15)
    keys = _mix(_mix(seeds[rows] + increment) + positions * increment)
    bits = _mix(keys.unsqueeze(1) + torch.arange(1, logits.size(1) + 1, device=logits.device) * increment)
    uniform = ((bits & (2**53 - 1)).double() + 0.5) * 2**-53
    noise = -torch.log(-torch.log1p(-uniform)).float()
    return torch.where(row_temperatures > 0, logits + noise, logits).argmax(dim=-1)
