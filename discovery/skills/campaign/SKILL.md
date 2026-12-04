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

## Mandatory 20-Minute Health Monitoring

While a live campaign is running, always monitor host and GPU health roughly
every 20 minutes (`monitoring.interval_seconds: 1200` runs automatically inside
`research run` and writes `.research/health/latest.json` and `history.jsonl`, or
run `research monitor` / `research monitor --watch` in a companion `tmux` pane):

- Check **disk usage** (`df -h`, HuggingFace cache size) and clear unused cached
  models or stale artifacts before free space drops below `min_free_disk_gb`.
- Check **GPU VRAM, utilization, and host RAM** (`nvidia-smi`, `research monitor`)
  for `VRAM_HIGH`, `RAM_HIGH`, or `JOB_STALLED` (0% GPU util with stale logs).
- Check job logs for **OOM / ENOSPC** (`CUDA out of memory`, `SIGKILL`/`137`,
  `No space left on device`) and intervene promptly (adjust batch size/precision,
  cancel hung jobs via `research stop --job ID`, or free disk and `research resume`).

Generate the research package with `research report`.
