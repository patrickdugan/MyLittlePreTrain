"""Deterministic canonical JSON, SHA-256 hashing, and safe path custody helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj deterministically to UTF-8 JSON bytes for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json_bytes(obj))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes to a sibling temp file, fsync, and atomically replace target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.tmp-")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> None:
    text = json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def validate_safe_id(value: str, label: str = "id") -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"invalid {label}: {value!r} (must match {_SAFE_ID_RE.pattern})")
    if ".." in value:
        raise ValueError(f"invalid {label}: must not contain '..'")
    return value


def resolve_within_root(root: Path, rel_or_abs: str | Path, *, label: str = "path") -> Path:
    """Resolve a path strictly inside `root`, rejecting URLs, traversal, and symlink escape."""
    raw = str(rel_or_abs)
    if _URL_SCHEME_RE.match(raw):
        raise ValueError(f"{label} must be a local file path, not a URL: {raw!r}")
    root_resolved = root.resolve()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root_resolved / candidate
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"{label} escapes allowed root {root_resolved}: {raw!r}") from exc
    return resolved


def normalize_text_for_overlap(text: str) -> str:
    return " ".join(text.lower().split())


def scrub_local_paths(obj: Any, *, extra_roots: tuple[Path, ...] = ()) -> Any:
    """Recursively replace local absolute home/user paths in receipts with placeholders."""
    home = str(Path.home())
    home_fwd = home.replace("\\", "/")
    replacements: list[tuple[str, str]] = []
    for root in extra_roots:
        r_str = str(root.resolve())
        replacements.append((r_str, "<REPO_ROOT>"))
        replacements.append((r_str.replace("\\", "/"), "<REPO_ROOT>"))
    replacements.append((home, "<HOME>"))
    replacements.append((home_fwd, "<HOME>"))

    def _scrub_str(val: str) -> str:
        out = val
        for src, dst in replacements:
            if src:
                out = out.replace(src, dst)
        # Also redact Windows drive user paths defensively.
        out = re.sub(r"[A-Za-z]:[/\\]Users[/\\][^/\\:\s\"']+", "<USER_DIR>", out)
        return out

    if isinstance(obj, str):
        return _scrub_str(obj)
    if isinstance(obj, list):
        return [scrub_local_paths(item, extra_roots=extra_roots) for item in obj]
    if isinstance(obj, dict):
        return {str(k): scrub_local_paths(v, extra_roots=extra_roots) for k, v in obj.items()}
    return obj
