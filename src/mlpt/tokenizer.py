"""Deterministic pinned byte-level tokenizer (256 byte tokens + 4 specials = 260)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .hashing import sha256_file, sha256_json

SPECIAL_TOKENS: dict[str, int] = {
    "<|pad|>": 256,
    "<|bos|>": 257,
    "<|eos|>": 258,
    "<|unk|>": 259,
}


def default_tokenizer_spec() -> dict[str, Any]:
    return {
        "schema": "mlpt.byte_tokenizer.v1",
        "name": "mlpt-byte-260-v1",
        "encoding": "utf-8",
        "byte_offset": 0,
        "num_byte_tokens": 256,
        "special_tokens": dict(SPECIAL_TOKENS),
        "vocab_size": 260,
        "license": "MIT",
        "origin": "repo-defined deterministic UTF-8 byte tokenizer",
    }


@dataclass(frozen=True)
class ByteTokenizer:
    spec: dict[str, Any]
    spec_sha256: str
    pad_id: int
    bos_id: int
    eos_id: int
    unk_id: int
    vocab_size: int

    @classmethod
    def from_file(cls, path: Path) -> "ByteTokenizer":
        spec = json.loads(path.read_text(encoding="utf-8"))
        file_hash = sha256_file(path)
        return cls._from_spec(spec, file_hash)

    @classmethod
    def default(cls) -> "ByteTokenizer":
        spec = default_tokenizer_spec()
        return cls._from_spec(spec, sha256_json(spec))

    @classmethod
    def _from_spec(cls, spec: dict[str, Any], digest: str) -> "ByteTokenizer":
        if spec.get("schema") != "mlpt.byte_tokenizer.v1":
            raise ValueError(f"unsupported tokenizer schema: {spec.get('schema')!r}")
        if spec.get("num_byte_tokens") != 256 or spec.get("byte_offset") != 0:
            raise ValueError("byte tokenizer must map bytes 0..255 at offset 0")
        specials = spec.get("special_tokens") or {}
        for name, expected_id in SPECIAL_TOKENS.items():
            if specials.get(name) != expected_id:
                raise ValueError(f"tokenizer special {name} mismatch: {specials.get(name)!r} != {expected_id}")
        vocab_size = int(spec["vocab_size"])
        if vocab_size != 260:
            raise ValueError(f"expected vocab_size 260, got {vocab_size}")
        return cls(
            spec=spec,
            spec_sha256=digest,
            pad_id=specials["<|pad|>"],
            bos_id=specials["<|bos|>"],
            eos_id=specials["<|eos|>"],
            unk_id=specials["<|unk|>"],
            vocab_size=vocab_size,
        )

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(text.encode("utf-8"))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = True) -> str:
        raw = bytearray()
        for token_id in ids:
            if 0 <= token_id <= 255:
                raw.append(token_id)
            elif not skip_special:
                for tok, tid in SPECIAL_TOKENS.items():
                    if tid == token_id:
                        raw.extend(tok.encode("utf-8"))
                        break
        return raw.decode("utf-8", errors="replace")
