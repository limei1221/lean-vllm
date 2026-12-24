import torch

from lean_vllm.engine.buffers import HostTensor, StagedWriteTensor, add_rows
from lean_vllm.engine.step_input import NewRequest, StepInput


class RequestState:
    """Per-request state, one fixed row per request from its first step until it finishes or is preempted.

    Rows are in no particular order: each step gathers its inputs from them in batch order. Preemption frees the row,
    and the request later rejoins as a new one, so no backup copy is kept.
    """

    def __init__(
        self, num_rows: int, max_num_blocks: int, num_speculative_tokens: int, vocab_size: int, device: torch.device
    ):
        self.num_rows = num_rows
        self.num_speculative_tokens = num_speculative_tokens
        self.vocab_size = vocab_size
        self.device = device
        self.rows: dict[int, int] = {}  # seq_id -> row
        self.free_rows = list(range(num_rows))
        self.token_ids: dict[int, list[int]] = {}  # by seq_id: the tokens to prefill
        self.block_tables = StagedWriteTensor((num_rows, max_num_blocks), torch.int32, device)
        # Written by the host when a request joins, then by the device, which alone knows how many drafts were kept.
        self.num_computed_tokens = StagedWriteTensor((num_rows,), torch.int64, device)
        # Written by the device alone.
        self.last_token_ids = torch.zeros(num_rows, dtype=torch.int64, device=device)
        self.draft_token_ids = torch.zeros(num_rows, num_speculative_tokens, dtype=torch.int64, device=device)
        self.temperature = HostTensor(num_rows, torch.float32, device)
        self.top_k = HostTensor(num_rows, torch.int64, device)
        self.top_p = HostTensor(num_rows, torch.float32, device)
        self.seeds = HostTensor(num_rows, torch.int64, device)

    @property
    def _host_written(self) -> list[HostTensor | StagedWriteTensor]:
        return [self.block_tables, self.num_computed_tokens, self.temperature, self.top_k, self.top_p, self.seeds]

    def update(self, step: StepInput):
        """Apply the step's joins, departures and new blocks. Work already queued still sees the old rows."""
        for seq_id in step.released:
            self.release(seq_id)
        for request in step.new:
            self._add(request)
        for seq_id, start, block_ids in step.new_blocks:
            self.block_tables.stage(self.rows[seq_id], start, block_ids)
        for tensor in self._host_written:
            tensor.apply()

    def release(self, seq_id: int):
        self.free_rows.append(self.rows.pop(seq_id))
        del self.token_ids[seq_id]

    def _add(self, request: NewRequest):
        assert request.seq_id not in self.rows
        if not self.free_rows:
            self._grow()
        row = self.rows[request.seq_id] = self.free_rows.pop()
        self.token_ids[request.seq_id] = request.token_ids
        self.num_computed_tokens.stage(row, 0, [request.num_computed_tokens])
        self.temperature[row] = request.temperature
        # A top_k at or past the vocab size filters nothing, and a huge one would overflow the tensor.
        self.top_k[row] = request.top_k if 0 < request.top_k < self.vocab_size else 0
        self.top_p[row] = request.top_p
        self.seeds[row] = request.seed

    def _grow(self):
        """Double the rows. The scheduler caps a step's sequences, not the running ones, so a burst may need more."""
        for tensor in self._host_written:
            tensor.grow(self.num_rows)
        self.last_token_ids = add_rows(self.last_token_ids, self.num_rows)
        self.draft_token_ids = add_rows(self.draft_token_ids, self.num_rows)
        self.free_rows = list(range(self.num_rows, 2 * self.num_rows))
        self.num_rows *= 2
