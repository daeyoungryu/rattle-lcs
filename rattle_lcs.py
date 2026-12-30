"""Unicode longest common subsequences and token-level ROUGE-L."""

from __future__ import annotations

import os
import re
import struct
import subprocess
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

_MAX_BYTES = 16 * 1024 * 1024


class InvalidInput(RuntimeError):
    """An input record failed validation in the worker."""


def _engine() -> Path:
    path = os.getenv("RATTLE_LCS_BIN")

    if path:
        return Path(path).resolve()
    name = "_rattle_lcs_data"
    binary = Path(__file__).with_name(name) / "worker"
    if not binary.is_file():
        from importlib.metadata import distribution

        binary = Path(distribution("rattle-lcs").locate_file(name)) / "worker"
    return binary


def _send(request: bytearray) -> bytes:
    if not request:
        return b""
    binary = _engine()
    if not binary.is_file():
        raise FileNotFoundError("Install the wheel or set RATTLE_LCS_BIN")
    run = subprocess.run(
        [str(binary)], check=False, input=request, capture_output=True, timeout=120
    )
    if run.returncode == 2:
        raise InvalidInput("Rattle worker failed with exit code 2")
    if run.returncode:
        raise RuntimeError(f"Rattle worker failed with exit code {run.returncode}")
    return run.stdout


_LIMIT = 4096

_HEADER = struct.Struct("<III")

_WORD = struct.Struct("<I")

_TERMS = re.compile("[a-z0-9]+")

TextPairs = Iterable[tuple[str, str]]


class Score(NamedTuple):
    precision: float
    recall: float
    fmeasure: float


def tokenize(text: str) -> list[str]:
    """Match rouge-score 0.1.2 default English tokenization without stemming."""
    return _TERMS.findall(text.lower())


def score_from_length(common: int, target: int, prediction: int) -> Score:
    """Convert an LCS length and two token counts to ROUGE-L scores."""
    if not 0 <= common <= min(target, prediction):
        raise ValueError("Inconsistent LCS and token counts")
    if not target or not prediction:
        return Score(0.0, 0.0, 0.0)
    p, r = common / prediction, common / target
    return Score(p, r, 2 * p * r / (p + r) if common else 0.0)


def _counts(request: bytearray, count: int) -> tuple[int, ...]:
    result = _send(request)
    if len(result) != 4 * count:
        raise RuntimeError("Wrong result size from Rattle worker")
    return struct.unpack(f"<{count}I", result)


def _header(request: bytearray, op: int, n: int, m: int) -> None:
    if max(n, m) > (_LIMIT * 2 if op == 2 else _LIMIT):
        raise ValueError("At most 4096 items per sequence")
    if len(request) + _HEADER.size + 4 * (n + m) > _MAX_BYTES:
        raise ValueError("Request exceeds 16 MiB, use smaller batches")
    request.extend(_HEADER.pack(op, n, m))


def _texts(a: str, b: str) -> None:
    if not isinstance(a, str) or not isinstance(b, str):
        raise TypeError("Expected pairs of strings")


def rouge_l_batch(
    pairs: TextPairs, *, tokenizer: Callable[[str], Sequence[str]] = tokenize
) -> list[Score]:
    """Return ROUGE-L for ordered (target, prediction) pairs."""
    request = bytearray()
    counts = []
    for a, b in pairs:
        _texts(a, b)
        x, y = tokenizer(a), tokenizer(b)
        n, m = len(x), len(y)
        _header(request, 0, n, m)
        counts.append((n, m))
        ids: dict[str, int] = {}
        for tokens in (x, y):
            values = [ids.setdefault(t, len(ids)) for t in tokens]
            request.extend(struct.pack(f"<{len(tokens)}I", *values))
    lengths = _counts(request, len(counts))
    return [
        score_from_length(k, n, m) for k, (n, m) in zip(lengths, counts, strict=True)
    ]


def _strings(pairs: TextPairs, op: int) -> tuple[bytearray, list[int]]:
    request = bytearray()
    limits = []
    for a, b in pairs:
        _texts(a, b)
        _header(request, op, len(a), len(b))
        request.extend(a.encode("utf-32-le", "surrogatepass"))
        request.extend(b.encode("utf-32-le", "surrogatepass"))
        limits.append(min(len(a), len(b)))
    return request, limits


def lcs_length_batch(pairs: TextPairs) -> list[int]:
    """Compute textdistance.lcsseq.similarity for pairs of strings."""
    request, limits = _strings(pairs, 0)
    return list(_counts(request, len(limits)))


def lcsseq_batch(pairs: TextPairs) -> list[str]:
    """Reconstruct textdistance.lcsseq strings including its choice on ties."""
    request, limits = _strings(pairs, 1)
    data = _send(request)
    answers = []
    pos = 0
    for limit in limits:
        if len(data) < pos + 4:
            raise RuntimeError("Missing subsequence length")
        size = _WORD.unpack_from(data, pos)[0]
        pos += 4
        end = pos + size * 4
        if size > limit or end > len(data):
            raise RuntimeError("Invalid subsequence size")
        answers.append(data[pos:end].decode("utf-32-le", "surrogatepass"))
        pos = end
    if pos != len(data):
        raise RuntimeError("Unexpected trailing results")
    return answers


__all__ = [
    "Score",
    "lcs_length_batch",
    "lcsseq_batch",
    "rouge_l_batch",
    "score_from_length",
    "tokenize",
]
