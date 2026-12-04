# Discovery architecture

`research` keeps a campaign in the state directory next to its configuration.
A controller lock prevents two readers from advancing the same campaign.
Atomic campaign snapshots record each completed stage or result. Immutable
input snapshots and content-keyed knowledge caches let interrupted campaigns
continue with the same evidence. Manual supervisor packets use saved context
so changing free VRAM or elapsed time cannot invalidate a pending request.

| Component | Responsibility |
| --- | --- |
| `knowledge.py` | Snapshot notes, parallel extraction, hierarchical synthesis, paper provenance and targeted local retrieval |
| `providers.py` | Exact model configuration, native headless Antigravity calls, Responses API and manual requests |
| `science.py` | Validate hypothesis, experiment and claim contracts, score pilots and manage the ranked experiment backlog |
| `campaign.py` | Study design, screening, experiment orchestration, round decisions, checkpoints, branching and stopping |
| `engineering.py` | Frozen source bundles, fresh parallel reviews, bounded repair, correctness and sanity jobs, measured equivalence |
| `execution.py` | SQLite reservations, persistent job ownership, Linux process supervision, checkpoint and cancellation |
| `monitor.py` | Periodic (default 20-minute) disk, RAM, GPU VRAM/util, OOM/ENOSPC log scanning, stalled-job alerts, and auto-pause on critical disk |
| `report.py` | Publish a snapshot of scientific findings, raw results, code, benchmarks, logs and provenance |

The runner reserves the worst-case GPU time before executing each recipe.
Reservations count against the campaign, hypothesis and round, and against
the pilot cap during discovery pilots. A worker independent of the controller
supervises the owned process and records its result. Recovery reconciles
jobs by stable identity before scheduling. Named attempts can consume the
checkpoint of an earlier failed job for the same hypothesis. Jobs are
processed sequentially by the campaign. The runner also supports concurrent
callers with transactional reservation and overlapping-device exclusion.

The engineering gate audits the actual bundle before running correctness and
sanity checks. A performance change must preserve the result contract and
provide a measured improvement to displace the reference. Job and tool
records preserve adverse and failed outcomes. Confirmed claims must link to
a successful confirmation run.
