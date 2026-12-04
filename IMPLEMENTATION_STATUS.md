# Implementation status

| Area | Status |
| --- | --- |
| CPU path | Runs the real CLI, persisted state, audit and benchmark controller, job runner, evidence-driven supervisor loop and package exporter with deterministic mock providers. |
| Antigravity and OpenAI | Adapters exercised with stubbed native CLI and Responses API contracts. Actual account, installed CLI release and provider availability need a live check. |
| GPU | Tested reservation and ownership logic, timeout, cancellation, crash reconciliation and logical GPU-hour accounting. Physical CUDA and accelerator speedups need measurements on the supplied host. |
| Remote GPU | Launch the whole campaign on the existing GPU host. Cross-host scheduling and SSH lifecycle management are outstanding. |
| Literature | Note provenance and targeted retrieval are implemented. The opt-in upstream arXiv route supplies abstract-level metadata. Full-text novelty verification across venues remains a research step. |
| Scientific decisions | Adaptive requests use structured model proposals, with executable evidence, priority, branch and budget checks. The run records whether scientific findings are exploratory, inconclusive or scoped confirmation. |
| Computation reuse | Completed attempts and the engineering checks for a source bundle are reused on recovery. Workload-specific activations and model caches need to be implemented and validated in each experiment bundle. |

Use `python -m pytest -q discovery_tests` for targeted regression coverage.
At delivery, 39 discovery tests and 1,226 upstream tests passed. The upstream
suite skipped 45 environment-dependent tests. The example uses synthetic notes
and a deterministic classifier, giving a
cheap way to inspect the end-to-end evidence and decision artifacts.
