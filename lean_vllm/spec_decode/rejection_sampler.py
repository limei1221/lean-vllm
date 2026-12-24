import torch

from lean_vllm.spec_decode.config import PLACEHOLDER_TOKEN_ID


def verify_drafts(
    sampled: torch.Tensor,
    sampling_rows: torch.Tensor,
    columns: torch.Tensor,
    draft_token_ids: torch.Tensor,
    num_draft_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep each row's drafts up to the first that differs from the token sampled at its position.

    MTP drafts greedily, so this is rejection sampling (Leviathan et al. 2023): the target samples draft d with
    probability p(d), which is when to accept it, and a sampled token other than d follows p with d excluded.
    sampled holds one token per logits row, which sampling_rows and columns place in a [rows, k + 1] grid.
    draft_token_ids is [rows, k], of which each row verifies the first num_draft_tokens.
    Return the tokens [rows, k + 1] padded with PLACEHOLDER_TOKEN_ID, the number of drafts kept, and the last tokens.
    """
    num_rows, k = draft_token_ids.shape
    tokens = torch.full((num_rows, k + 1), PLACEHOLDER_TOKEN_ID, dtype=torch.int64, device=sampled.device)
    tokens[sampling_rows, columns] = sampled
    all_columns = torch.arange(k + 1, device=sampled.device)
    matches = (tokens[:, :k] == draft_token_ids) & (all_columns[:k] < num_draft_tokens.unsqueeze(1))
    num_accepted = matches.long().cumprod(dim=1).sum(dim=1)
    last_token_ids = tokens.gather(1, num_accepted.unsqueeze(1)).squeeze(1)
    tokens.masked_fill_(all_columns > num_accepted.unsqueeze(1), PLACEHOLDER_TOKEN_ID)
    return tokens, num_accepted, last_token_ids
