## What does this PR change?

<!-- One or two sentences. Link the issue with "Fixes #NN" if there is one. -->

## Why?

<!-- The engineering problem: a parity failure, a missing adapter, a wrong number, ... -->

## How was it tested?

<!-- Required for code changes. CPU-only tests must stay green for contributors without CUDA. -->

- [ ] `make check` passes locally (ruff + pytest)
- [ ] New/changed behaviour is covered by a test (or `skipif`-guarded with a reason)
- [ ] Heavy imports stay lazy and their errors name the pip extra
- [ ] Docs updated (README / CONTRIBUTING) if the CLI or plugin contract changed
- [ ] Any benchmark numbers were actually measured — GPU + precision mode + batch sizes listed below

## Benchmark evidence (only for perf/precision PRs)

| GPU | model | backend | batch | p50 ms | p95 ms | AP / AP50 |
| --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |
