"""What the engine sends every rank each step: new requests in full, and only changes for the ones the ranks hold."""

from dataclasses import dataclass, field

from lean_vllm.engine.scheduler import SchedulerOutput
from lean_vllm.engine.sequence import Sequence


@dataclass(slots=True)
class NewRequest:
    """A request joining, or rejoining after preemption. token_ids holds every token to prefill."""

    seq_id: int
    token_ids: list[int]
    num_computed_tokens: int
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int = 0


@dataclass(slots=True)
class StepInput:
    released: list[int] = field(default_factory=list)  # held requests that finished or were preempted
    new: list[NewRequest] = field(default_factory=list)
    new_blocks: list[tuple[int, int, list[int]]] = field(default_factory=list)  # (seq_id, first column, block ids)
    # One entry per scheduled sequence, in scheduler order.
    seq_ids: list[int] = field(default_factory=list)
    num_computed_tokens: list[int] = field(default_factory=list)  # assumes a step in flight keeps all its drafts
    num_scheduled_tokens: list[int] = field(default_factory=list)
    is_prefill: list[bool] = field(default_factory=list)
    samples: list[bool] = field(default_factory=list)
    is_dummy: bool = False  # warmup or capture: fresh prompts with no KV-cache blocks, released after the step

    @classmethod
    def dummy(cls, num_seqs: int, seq_len: int) -> "StepInput":
        seq_ids = [-1 - i for i in range(num_seqs)]  # real ids start at 0
        return cls(
            new=[NewRequest(seq_id, [0] * seq_len, 0) for seq_id in seq_ids],
            seq_ids=seq_ids,
            num_computed_tokens=[0] * num_seqs,
            num_scheduled_tokens=[seq_len] * num_seqs,
            is_prefill=[True] * num_seqs,
            samples=[True] * num_seqs,
            is_dummy=True,
        )


class StepInputBuilder:
    """Turn scheduler outputs into step inputs, tracking which requests and blocks the ranks already hold."""

    def __init__(self, seed: int):
        self.seed = seed
        self.first_seq_id = next(Sequence.counter)  # seeds then depend on request order, not on earlier engines
        self.num_sent_blocks: dict[int, int] = {}  # by seq_id, for every request the ranks hold

    def build(self, output: SchedulerOutput) -> StepInput:
        sent = self.num_sent_blocks
        step = StepInput(released=[i for i in output.released_seq_ids if sent.pop(i, None) is not None])
        for seq in output.scheduled:
            if seq.seq_id not in sent:
                assert seq.is_prefill, "a request must join with a prefill"
                step.new.append(self._new_request(seq))
                sent[seq.seq_id] = 0
            num_sent = sent[seq.seq_id]
            if num_sent < len(seq.block_table):
                step.new_blocks.append((seq.seq_id, num_sent, seq.block_table[num_sent:]))
                sent[seq.seq_id] = len(seq.block_table)
            step.seq_ids.append(seq.seq_id)
            step.num_computed_tokens.append(seq.num_cached_tokens)
            step.num_scheduled_tokens.append(seq.num_scheduled_tokens)
            step.is_prefill.append(seq.is_prefill)
            step.samples.append(seq.num_cached_tokens + seq.num_scheduled_tokens >= seq.num_planned_tokens)
        return step

    def _new_request(self, seq: Sequence) -> NewRequest:
        return NewRequest(
            seq_id=seq.seq_id,
            token_ids=seq.token_ids,
            num_computed_tokens=seq.num_cached_tokens,
            temperature=seq.temperature,
            top_k=seq.top_k,
            top_p=seq.top_p,
            seed=hash((self.seed, seq.seq_id - self.first_seq_id)),  # a hash of ints is the same in every process
        )
