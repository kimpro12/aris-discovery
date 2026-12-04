---
name: discovery-campaign
description: Run an ARIS Discovery campaign from prepared paper notes.
---

# Discovery campaign

Read the project research config and run `research doctor` and
`research validate`. Use `research run` and follow the campaign status. Use
the manual provider response file when requested and approve a completed
round at a configured human checkpoint. Keep proposed scientific work in
the structured supervisor response and run recipes through the harness so
compute and the audit gate are enforced.

Use paired evidence and essential controls to interpret pilots. Increase
seeds, model count or dataset count when resolving an uncertainty could
materially change the conclusion. Keep optional work in the backlog.

## Mandatory 20-Minute Health Monitoring & Auto-Remediation

While a live campaign is running, always monitor host and GPU health roughly
every 20 minutes (`monitoring.interval_seconds: 1200` runs automatically inside
`research run` and writes `.research/health/latest.json` and `history.jsonl`, or
run `research monitor` / `research monitor --watch` in a companion `tmux` pane).
**Prefer automatic remediation over stopping the campaign; only pause/stop as a
last resort when disk remains critically full after cleanup:**

- **Disk pressure (`auto_cleanup_disk: true`)**: Automatically reclaim disposable
  caches first (`pip`/`uv` caches, stale `/tmp/discovery-agy-*`, checkpoints of
  already-succeeded jobs, and oldest unused HuggingFace Hub models `models--*`
  until `target_free_disk_gb` is restored) without touching durable state,
  results, or failed-job resume checkpoints. Only pause if free space stays
  below `min_free_disk_gb` after cleanup.
- **OOM recovery (`cuda_oom` / `host_oom`)**: Never abort the campaign on an OOM.
  The harness automatically diagnoses OOM logs (`diagnose_job_failure`) and feeds
  concrete memory-reduction instructions (reduce `batch_size`, use `bf16`/8-bit,
  `torch.inference_mode()`, `gc.collect()` + `torch.cuda.empty_cache()`, smaller
  model) into `repair` and `supervise` so the next attempt self-heals.
- **Stalled jobs**: Check `nvidia-smi` and `research monitor`; cancel only a
  truly hung job via `research stop --job ID` rather than stopping the campaign.

Generate the research package with `research report`.
