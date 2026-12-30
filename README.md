# rattle-lcs

Compare pairs of strings by longest common subsequence (LCS), or score a batch of predictions against reference texts with ROUGE-L. A subsequence can skip characters while preserving their order.

```python
from rattle_lcs import (
    Score,
    lcs_length_batch,
    lcsseq_batch,
    rouge_l_batch,
    score_from_length,
    tokenize,
)

pairs = [("ab", "ba"), ("서울역", "서울시")]
assert lcs_length_batch(pairs) == [1, 2]
assert lcsseq_batch(pairs) == ["a", "서울"]
assert tokenize("Train 23!") == ["train", "23"]
score = rouge_l_batch([("서울 출발", "서울 도착")], tokenizer=str.split)[0]
assert score == score_from_length(1, 2, 2) == Score(0.5, 0.5, 0.5)
```

The string functions compare Unicode code points and follow the tie choices of `textdistance.lcsseq` 4.6.3. ROUGE-L expects `(target, prediction)` pairs. The default tokenizer lowercases text and extracts ASCII letters and digits without stemming. Supply a tokenizer for other scripts. Each side may contain up to 4,096 code points for string comparison or 4,096 tokens for ROUGE-L. Encoded batches are limited to 16 MiB.

## Install

Use Python 3.10 or newer on Linux x86-64 with AVX2. For a source build, install the [pinned rattleup toolchain](https://github.com/mikamika06/rattleup/releases/tag/rattle-3237c1496) and put its `bin` directory on PATH. The expected SHA-256 of `rattle-x86_64-linux.tar.zst` is `71fce15c5c67b74e81a5236d9e5d1a3018adb6ad7244cd82bafa6cd810b3d78f`. Use the compiler and standard library from this same unofficial distribution.

From this directory in a virtual environment, run

```sh
python -m pip install .
```

The wheel contains a dedicated worker and its notices. It requires neither the compiler nor any other Python package at runtime. Use batches of trusted local data. Each call that reaches the worker starts a fresh process. Small inputs can be faster in Python.

## Test

The test extra installs reference implementations. Use CPython 3.12 for these tests. Some reference libraries require a newer version than the runtime minimum.

```sh
python -m pip install '.[test]'
python -I -m pytest --import-mode=importlib -q test_api.py
```

The compiler checks 7 local postconditions in `main.rt`. The contracts apply to the annotated helpers. Tests cover the surrounding algorithm, Python conversion and worker protocol. The build runs `rattle-run --proved --release`. A successful build does not establish end-to-end correctness.

This standalone distribution derives from [rattle-seqmetrics](https://github.com/daeyoungryu/rattle-seqmetrics/tree/d42950976fb83b676985e085d0d16c4b4dd2bd37). It has its own source, distribution name and executable. The project source is MIT licensed. Bundled runtime components retain their own notices.

## Runtime attribution

Rattle  
Copyright 2026 Anthropic PBC

This product includes software developed at Anthropic PBC.
