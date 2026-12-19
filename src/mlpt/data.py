"""Deterministic corpus loading, packing, cursoring, and exact token/batch accounting."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .hashing import resolve_within_root, sha256_bytes, sha256_json
from .tokenizer import ByteTokenizer


@dataclass(frozen=True)
class EncodedExample:
    record_id: str
    source_family: str
    text_sha256: str
    input_ids: list[int]
    labels: list[int]
    non_pad_len: int
    supervised_len: int
    prompt_unsupervised_len: int
    padding_len: int


def _encode_example(rec: dict[str, Any], tok: ByteTokenizer, seq_len: int, ignore_index: int) -> EncodedExample:
    prompt_ids = tok.encode(rec["prompt"], add_bos=True, add_eos=False)
    comp_ids = tok.encode(rec["completion"], add_bos=False, add_eos=True)
    full = (prompt_ids + comp_ids)[: seq_len + 1]
    if len(full) < 2:
        raise ValueError(f"record {rec.get('id')!r} encoded to fewer than 2 tokens")

    inp = full[:-1]
    tgt = full[1:]
    prompt_boundary = len(prompt_ids)
    labels: list[int] = []
    supervised = 0
    prompt_unsup = 0
    for i, target_tok in enumerate(tgt):
        target_pos_in_full = i + 1
        if target_pos_in_full >= prompt_boundary:
            labels.append(target_tok)
            supervised += 1
        else:
            labels.append(ignore_index)
            prompt_unsup += 1

    non_pad = len(inp)
    pad_len = seq_len - non_pad
    if pad_len > 0:
        inp = inp + [tok.pad_id] * pad_len
        labels = labels + [ignore_index] * pad_len

    return EncodedExample(
        record_id=str(rec["id"]),
        source_family=str(rec["source_family"]),
        text_sha256=str(rec.get("text_sha256", "")),
        input_ids=inp,
        labels=labels,
        non_pad_len=non_pad,
        supervised_len=supervised,
        prompt_unsupervised_len=prompt_unsup,
        padding_len=pad_len,
    )


def load_encoded_split(
    root: Path,
    shards: list[dict[str, Any]],
    tok: ByteTokenizer,
    seq_len: int,
    ignore_index: int = -100,
) -> list[EncodedExample]:
    examples: list[EncodedExample] = []
    for shard in shards:
        path = resolve_within_root(root, shard["path"], label="shard.path")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            examples.append(_encode_example(rec, tok, seq_len, ignore_index))
    return examples


def epoch_permutation(n_examples: int, seed: int, epoch: int) -> list[int]:
    if n_examples < 1:
        raise ValueError("cannot permute empty dataset")
    rng = random.Random((int(seed) ^ ((int(epoch) + 1) * 0x9E3779B1)) & 0xFFFFFFFFFFFFFFFF)
    order = list(range(n_examples))
    rng.shuffle(order)
    return order


@dataclass(frozen=True)
class MicroBatch:
    input_ids: torch.Tensor
    labels: torch.Tensor
    record_ids: list[str]
    epoch_offsets: list[tuple[int, int]]
    total_positions: int
    non_pad_positions: int
    supervised_tokens: int
    prompt_unsupervised_tokens: int
    padding_tokens: int
    epoch_repeated_examples: int
    batch_digest: str


class DeterministicBatchStream:
    """Stateless-friendly deterministic stream with exact cursor & digest state."""

    def __init__(
        self,
        examples: list[EncodedExample],
        *,
        seed: int,
        micro_batch_size: int,
        seq_len: int,
        ignore_index: int = -100,
    ) -> None:
        if not examples:
            raise ValueError("train examples must be non-empty")
        self.examples = examples
        self.n_examples = len(examples)
        self.seed = int(seed)
        self.micro_batch_size = int(micro_batch_size)
        self.seq_len = int(seq_len)
        self.ignore_index = int(ignore_index)

        self.epoch = 0
        self.offset = 0
        self.micro_batches_served = 0
        self.stream_sha256 = sha256_bytes(f"mlpt.stream.v1:{seed}:{self.n_examples}".encode("utf-8"))
        self.seen_unique_ids: set[str] = set()
        self._perm_cache: dict[int, list[int]] = {}
        self._perm_hash_cache: dict[int, str] = {}

    def _get_perm(self, epoch: int) -> list[int]:
        if epoch not in self._perm_cache:
            perm = epoch_permutation(self.n_examples, self.seed, epoch)
            self._perm_cache[epoch] = perm
            self._perm_hash_cache[epoch] = sha256_json(perm)
        return self._perm_cache[epoch]

    def current_perm_sha256(self) -> str:
        self._get_perm(self.epoch)
        return self._perm_hash_cache[self.epoch]

    def next_micro_batch(self, *, step_idx: int, micro_idx: int, device: torch.device) -> MicroBatch:
        chosen: list[EncodedExample] = []
        epoch_offsets: list[tuple[int, int]] = []
        epoch_repeats = 0

        for _ in range(self.micro_batch_size):
            perm = self._get_perm(self.epoch)
            rec_idx = perm[self.offset]
            ex = self.examples[rec_idx]
            chosen.append(ex)
            epoch_offsets.append((self.epoch, self.offset))
            if self.epoch > 0 or ex.record_id in self.seen_unique_ids:
                epoch_repeats += 1
            self.seen_unique_ids.add(ex.record_id)
            self.offset += 1
            if self.offset >= self.n_examples:
                self.epoch += 1
                self.offset = 0

        inp_t = torch.tensor([ex.input_ids for ex in chosen], dtype=torch.long)
        lbl_t = torch.tensor([ex.labels for ex in chosen], dtype=torch.long)

        non_pad = sum(ex.non_pad_len for ex in chosen)
        sup = sum(ex.supervised_len for ex in chosen)
        prompt_unsup = sum(ex.prompt_unsupervised_len for ex in chosen)
        pad = sum(ex.padding_len for ex in chosen)
        total = self.micro_batch_size * self.seq_len
        assert total == non_pad + pad, "total_positions invariant violated"
        assert non_pad == sup + prompt_unsup, "non_pad invariant violated"

        rec_ids = [ex.record_id for ex in chosen]
        digest = sha256_json(
            {
                "step": step_idx,
                "micro": micro_idx,
                "epoch_offsets": epoch_offsets,
                "record_ids": rec_ids,
                "input_sha256": sha256_bytes(inp_t.numpy().tobytes()),
                "labels_sha256": sha256_bytes(lbl_t.numpy().tobytes()),
            }
        )
        self.stream_sha256 = sha256_bytes(f"{self.stream_sha256}:{digest}".encode("utf-8"))
        self.micro_batches_served += 1

        return MicroBatch(
            input_ids=inp_t.to(device),
            labels=lbl_t.to(device),
            record_ids=rec_ids,
            epoch_offsets=epoch_offsets,
            total_positions=total,
            non_pad_positions=non_pad,
            supervised_tokens=sup,
            prompt_unsupervised_tokens=prompt_unsup,
            padding_tokens=pad,
            epoch_repeated_examples=epoch_repeats,
            batch_digest=digest,
        )

    def cursor_state(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "offset": self.offset,
            "micro_batches_served": self.micro_batches_served,
            "n_examples": self.n_examples,
            "seed": self.seed,
            "current_perm_sha256": self.current_perm_sha256(),
            "stream_sha256": self.stream_sha256,
            "seen_unique_ids": sorted(self.seen_unique_ids),
        }

    def load_cursor_state(self, state: dict[str, Any]) -> None:
        if int(state["n_examples"]) != self.n_examples:
            raise ValueError(f"data_cursor n_examples mismatch: {state['n_examples']} != {self.n_examples}")
        if int(state["seed"]) != self.seed:
            raise ValueError(f"data_cursor seed mismatch: {state['seed']} != {self.seed}")
        self.epoch = int(state["epoch"])
        self.offset = int(state["offset"])
        self.micro_batches_served = int(state["micro_batches_served"])
        self.stream_sha256 = str(state["stream_sha256"])
        self.seen_unique_ids = set(state.get("seen_unique_ids", []))
        if self.current_perm_sha256() != state["current_perm_sha256"]:
            raise ValueError("data_cursor permutation hash mismatch")
