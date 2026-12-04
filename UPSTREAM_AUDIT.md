# Upstream ARIS audit

Base commit `ae2e4ae49d12ed8cce01f4927c43c7ade97271df` from
[wanshuiyin/Auto-claude-code-research-in-sleep](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep).
The original MIT license and attribution are retained. Two independent reviews
inspected the research workflows and the execution/provider infrastructure.

| Area | Upstream component | Discovery campaign integration |
| --- | --- | --- |
| Idea discovery and refinement | `skills/{idea-discovery,idea-creator,novelty-check,research-refine-pipeline}` compose prompt-level stages. Codex is mirrored under `skills/skills-codex`. | Uses the idea, novelty, pilot and tracker progression with an executable state machine and note-first synthesis. |
| Literature | `tools/arxiv_fetch.py` and `tools/verify_papers.py` are executable. Claude research skills include verification. The Codex mirror omits some of those calls. | Reuses the upstream arXiv search helper on opt-in from the source checkout. Records coverage and abstracts. Notes retain paper IDs and source hashes. |
| Reviewer routing | `tools/reviewer_route.py` resolves routes, with cross-family and provisional distinctions. Research Review defaults to an intensive review workflow. | Both Research Review instructions route campaign tasks to the discovery protocol. Campaign adapters pin role and model. |
| Experiment bridge | `skills/experiment-bridge/SKILL.md` specifies plan, build, review, sanity and deployment. Completion is an agent-produced handoff. | Implements the build/check/execute handoff with verified source, result and budget contracts. |
| Execution and monitoring | Canonical `skills/experiment-queue/scripts/queue_manager.py` handles GPU selection, dependencies and screen. `tools/watchdog.py` observes activity. `aris-monitor/` observes desktop sessions. | The new runner owns its process descendants and transactional budgets. Upstream watchdog is available independently for monitoring. |
| State and memory | `tools/run_state.py` locks and writes phase state. Its review-phase semantics treat ordinary discovery `done` differently from completed review decisions. `tools/research_wiki.py` implements structured entries and graph edges. | Campaign checkpoints record phase and job identities separately. The memory export follows the paper, hypothesis, experiment and claim relationship model. |
| Antigravity | `mcp-servers/antigravity-exec` provides an NDJSON review bridge. `mcp-servers/model-worker` also supports an Antigravity author lane. | Uses the native headless CLI and isolates each auditor call. Neon is pinned explicitly and the adapter checks the reported model when the CLI provides it. |
| GPU provision | Upstream run skills cover local, SSH, Modal and Vast. Some routes start paid instances. | Executes on a Linux host already supplied by the researcher. |
| Tests | Upstream Python tests cover provider bridges, watchdog, state, wiki and monitors. | Adds isolated provider, execution, audit, campaign and package regressions. |

Other upstream constraints observed during review include parent workflows
advancing on artifact presence, a Codex idea reviewer step that can inherit
the generator context, and discovery gate sections that confuse nested
headings with empty content. The new campaign uses structured records and
explicit stage completion for those decisions.
