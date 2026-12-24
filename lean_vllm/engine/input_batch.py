"""Build a step's model inputs on the device, by gathering request state in batch order.

The host plans the layout. The device fills in what only it may know: sampled tokens, drafts, and the positions that
depend on how many drafts the step before kept.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from lean_vllm.engine.buffers import copy_to_device, upload
from lean_vllm.engine.request_state import RequestState
from lean_vllm.engine.step_input import StepInput
from lean_vllm.spec_decode.mtp_proposer import DraftInputs

_IMPORT_ERROR: ImportError | None = None
try:
    import triton
    import triton.language as tl
except ImportError as e:  # installed by the cuda extra
    _IMPORT_ERROR = e
else:

    @triton.jit
    def fill_inputs_kernel(
        rows_ptr,
        cu_seqlens_q_ptr,
        is_decode_ptr,
        num_computed_tokens_ptr,
        last_token_ids_ptr,
        draft_token_ids_ptr,
        draft_stride,
        block_tables_ptr,
        block_table_stride,
        block_size,
        input_ids_ptr,
        positions_ptr,
        slot_mapping_ptr,
        context_lens_ptr,
        HAS_DRAFTS: tl.constexpr,
        HAS_BLOCKS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fill one batch row per program."""
        batch_row = tl.program_id(0)
        row = tl.load(rows_ptr + batch_row)
        first = tl.load(cu_seqlens_q_ptr + batch_row)
        query_len = (tl.load(cu_seqlens_q_ptr + batch_row + 1) - first).to(tl.int32)
        num_computed = tl.load(num_computed_tokens_ptr + row)
        is_decode = tl.load(is_decode_ptr + batch_row) != 0
        tl.store(context_lens_ptr + batch_row, (num_computed + query_len).to(tl.int32))
        if is_decode:
            tl.store(input_ids_ptr + first, tl.load(last_token_ids_ptr + row))
        for start in tl.range(0, query_len, BLOCK):
            offsets = start + tl.arange(0, BLOCK)
            mask = offsets < query_len
            positions = num_computed + offsets
            tl.store(positions_ptr + first + offsets, positions, mask=mask)
            if HAS_BLOCKS:
                block_ptrs = block_tables_ptr + row * block_table_stride + positions // block_size
                blocks = tl.load(block_ptrs, mask=mask, other=0).to(tl.int64)
                slots = blocks * block_size + positions % block_size
                tl.store(slot_mapping_ptr + first + offsets, slots.to(tl.int32), mask=mask)
            if HAS_DRAFTS:
                draft_mask = mask & (offsets > 0) & is_decode
                draft_ptrs = draft_token_ids_ptr + row * draft_stride + offsets - 1
                drafts = tl.load(draft_ptrs, mask=draft_mask, other=0)
                tl.store(input_ids_ptr + first + offsets, drafts, mask=draft_mask)


@dataclass(slots=True)
class InputBatch:
    """One step's inputs. Batch rows put sequences of decode_query_len first; sampling rows keep scheduler order."""

    input_ids: torch.Tensor
    positions: torch.Tensor
    context: dict  # keyword arguments of set_context
    rows: torch.Tensor  # state row of each batch row
    num_scheduled_tokens: torch.Tensor  # per batch row
    sampling_state_rows: torch.Tensor  # state row of each sampling row
    sampling_state_rows_host: np.ndarray
    num_draft_tokens: torch.Tensor  # drafts to verify per sampling row
    # One entry per logits row: a sampling row has one for each draft and one for the token after them.
    logits_state_rows: torch.Tensor
    logits_positions: torch.Tensor  # position in the sequence of the token each logits row samples
    logits_sampling_rows: torch.Tensor
    logits_columns: torch.Tensor  # offset within the sampling row's logits
    draft_inputs: DraftInputs | None  # None without a drafter


def decode_query_len(lens: np.ndarray, num_speculative_tokens: int) -> int:
    """Choose one query length for MLA decode, which requires the same length for every row in a call.

    Use the most common length at or below 1 + num_speculative_tokens. Choose the shorter length on ties,
    or 1 if no length qualifies.
    """
    short = lens[lens <= 1 + num_speculative_tokens]
    if not short.size:
        return 1

    counts = np.bincount(short)
    most_common_length = np.argmax(counts)
    return int(most_common_length)


def prepare_batch(step: StepInput, state: RequestState, block_size: int, decodes_latents: bool) -> InputBatch:
    """Lay out a batch of prompt chunks, decode rows, or both, and gather its inputs from state."""
    num_rows, k = len(step.seq_ids), state.num_speculative_tokens
    lens = np.array(step.num_scheduled_tokens, np.int64)
    query_len = decode_query_len(lens, k)
    order = np.argsort(lens != query_len, kind="stable")  # order[batch_row] -> scheduler index
    batch_row_of = np.empty(num_rows, np.int64)
    batch_row_of[order] = np.arange(num_rows)
    sampling = batch_row_of[np.flatnonzero(step.samples)]  # batch rows that sample, in scheduler order

    seq_ids = [step.seq_ids[i] for i in order]
    rows = np.array([state.rows[seq_id] for seq_id in seq_ids], np.int64)
    lens = lens[order]
    starts = np.array(step.num_computed_tokens, np.int64)[order]
    prompts = np.array(step.is_prefill, bool)[order]
    num_drafts = np.where(prompts, 0, lens - 1)
    # A batch without prompts can use decode attention when all rows have the same query length and all
    # MLA backends can decode cached latents. Other batches with drafts use the prefill path.
    uniform = decodes_latents and bool((lens == query_len).all())
    is_prefill = bool(prompts.any()) or (bool(num_drafts.any()) and not uniform)
    if k and not prompts.all():
        if not decodes_latents or (is_prefill and bool((lens[~prompts] != query_len).any())):
            # Latent expansion needs exact key lengths on the host, so wait for the step in flight.
            starts = state.num_computed_tokens.tensor[copy_to_device(rows, state.device)].cpu().numpy()
    ends = starts + lens
    cu_q = np.concatenate([[0], np.cumsum(lens)])
    cu_k = np.concatenate([[0], np.cumsum(ends)])

    token_ids = np.zeros(cu_q[-1], np.int64)  # decode tokens are filled in on the device
    for i in np.flatnonzero(prompts):
        token_ids[cu_q[i] : cu_q[i + 1]] = state.token_ids[seq_ids[i]][starts[i] : ends[i]]
    last_index = cu_q[1:] - 1
    verify_index = last_index[sampling] - num_drafts[sampling]
    num_logits = num_drafts[sampling] + 1
    logits_rows = np.repeat(np.arange(len(sampling)), num_logits)
    logits_columns = np.arange(len(logits_rows)) - np.repeat(np.cumsum(num_logits) - num_logits, num_logits)
    arrays = dict(
        rows=rows,
        cu_q=cu_q,
        lens=lens,
        is_decode=~prompts,
        input_ids=token_ids,
        sampling_state_rows=rows[sampling],
        num_drafts=num_drafts[sampling],
        logits_index=verify_index[logits_rows] + logits_columns,
        logits_state_rows=rows[sampling][logits_rows],
        logits_rows=logits_rows,
        logits_columns=logits_columns,
    )
    if k:
        chunks = np.setdiff1d(np.arange(num_rows), sampling)  # prompt chunks that sample nothing
        next_token_ids = [state.token_ids[seq_ids[i]][ends[i]] for i in chunks]
        arrays.update(
            chunk_index=last_index[chunks],
            chunk_next_token_ids=np.array(next_token_ids, np.int64),
            verify_index=verify_index,
        )
    inputs = upload(arrays, state.device)

    input_ids = inputs["input_ids"]
    positions, slot_mapping, context_lens = fill_inputs(inputs, state, block_size, not step.is_dummy)
    cu_seqlens_k = F.pad(context_lens.cumsum(0), (1, 0)).int()
    block_tables = draft_block_tables = None
    if not step.is_dummy:
        # Every block the target or its drafter reads this step. A column past a row's own blocks is never read.
        num_blocks = (int(np.max(ends)) + k + block_size - 1) // block_size
        block_tables = state.block_tables.tensor[:, :num_blocks].index_select(0, inputs["rows"])
        if k:
            draft_block_tables = state.block_tables.tensor[:, :num_blocks].index_select(
                0, inputs["sampling_state_rows"]
            )
    context = dict(
        is_prefill=is_prefill,
        cu_seqlens_q=inputs["cu_q"].int(),
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=int(np.max(lens)),
        max_seqlen_k=int(np.max(ends)),
        cu_seqlens_q_host=cu_q.tolist(),
        cu_seqlens_k_host=cu_k.tolist(),  # upper bounds while a step with drafts is in flight
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        # Pure decode needs logits for every input token, so skip selecting individual hidden-state rows.
        logits_indices=inputs["logits_index"] if is_prefill else None,
        decode_query_len=query_len,
    )
    draft_inputs = None
    if k:
        draft_inputs = DraftInputs(
            input_ids=input_ids,
            positions=positions,
            max_position=max((ends[sampling] - 1).tolist(), default=0),
            chunk_index=inputs["chunk_index"],
            chunk_next_token_ids=inputs["chunk_next_token_ids"],
            verify_index=inputs["verify_index"],
            block_tables=draft_block_tables,
        )
    return InputBatch(
        input_ids=input_ids,
        positions=positions,
        context=context,
        rows=inputs["rows"],
        num_scheduled_tokens=inputs["lens"],
        sampling_state_rows=inputs["sampling_state_rows"],
        sampling_state_rows_host=rows[sampling],
        num_draft_tokens=inputs["num_drafts"],
        logits_state_rows=inputs["logits_state_rows"],
        logits_positions=positions[inputs["logits_index"]] + 1,
        logits_sampling_rows=inputs["logits_rows"],
        logits_columns=inputs["logits_columns"],
        draft_inputs=draft_inputs,
    )


def fill_inputs(
    inputs: dict[str, torch.Tensor], state: RequestState, block_size: int, has_blocks: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write decode tokens and drafts into input_ids. Return positions, slot mapping and context lengths."""
    use_triton = state.device.type == "cuda" and _IMPORT_ERROR is None
    return (_fill_inputs_triton if use_triton else _fill_inputs_torch)(inputs, state, block_size, has_blocks)


def _fill_inputs_triton(
    inputs: dict[str, torch.Tensor], state: RequestState, block_size: int, has_blocks: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_rows, num_tokens = inputs["rows"].numel(), inputs["input_ids"].numel()
    positions = torch.empty(num_tokens, dtype=torch.int64, device=state.device)
    slot_mapping = torch.empty(num_tokens if has_blocks else 0, dtype=torch.int32, device=state.device)
    context_lens = torch.empty(num_rows, dtype=torch.int32, device=state.device)
    fill_inputs_kernel[(num_rows,)](
        inputs["rows"],
        inputs["cu_q"],
        inputs["is_decode"],
        state.num_computed_tokens.tensor,
        state.last_token_ids,
        state.draft_token_ids,
        state.num_speculative_tokens,
        state.block_tables.tensor,
        state.block_tables.width,
        block_size,
        inputs["input_ids"],
        positions,
        slot_mapping,
        context_lens,
        HAS_DRAFTS=state.num_speculative_tokens > 0,
        HAS_BLOCKS=has_blocks,
        BLOCK=256,
    )
    return positions, slot_mapping, context_lens


def _fill_inputs_torch(
    inputs: dict[str, torch.Tensor], state: RequestState, block_size: int, has_blocks: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What fill_inputs_kernel computes, in PyTorch operations."""
    rows, input_ids = inputs["rows"], inputs["input_ids"]
    num_tokens = input_ids.numel()
    batch_rows = torch.repeat_interleave(inputs["lens"], output_size=num_tokens)  # batch row of each token
    offsets = torch.arange(num_tokens, device=state.device) - inputs["cu_q"][batch_rows]
    num_computed = state.num_computed_tokens.tensor[rows]
    positions = num_computed[batch_rows] + offsets
    context_lens = (num_computed + inputs["lens"]).int()
    state_rows = rows[batch_rows]
    # Each decode row's columns: its last token, then its drafts.
    decode_token_ids = torch.cat([state.last_token_ids.unsqueeze(1), state.draft_token_ids], dim=1)
    is_decode = inputs["is_decode"][batch_rows].bool()
    columns = offsets.clamp(max=state.num_speculative_tokens)  # prompt offsets run past them, and are not used
    input_ids.copy_(torch.where(is_decode, decode_token_ids[state_rows, columns], input_ids))
    if not has_blocks:
        return positions, torch.empty(0, dtype=torch.int32, device=state.device), context_lens
    blocks = state.block_tables.tensor[state_rows, positions // block_size].long()
    return positions, (blocks * block_size + positions % block_size).int(), context_lens
