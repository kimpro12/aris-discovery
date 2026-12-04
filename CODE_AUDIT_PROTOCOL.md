# Experiment code audit protocol

The discovery harness asks the executor for a source bundle tied to the experiment specification. A bundle contains UTF-8 source files, the Python entry point and CLI arguments, at least one correctness check, and at least one sanity check. It can include a bounded benchmark recipe and a list of scientific outputs to compare against the reference.

## Independent audits

Each auditor receives the specification, actual bundle, hardware profile, command contract, and its assigned audit topics. The harness starts a fresh provider request for each auditor. Audit requests carry no implementation transcript or earlier audit findings and do not use session resumption. In a live Neon campaign, these are independent Antigravity CLI runs. The mock provider exercises the controller using fixtures.

Auditors cover the mathematical intent, implementation and baseline validity, data leakage and split handling, reproducibility, and GPU performance. Auditor count is configurable. Each finding names a source file and inclusive line range, identifies the problem and its evidence, explains its scientific impact, and recommends a repair. Severity should reflect scientific or execution impact.

| Severity | Criteria |
| --- | --- |
| Critical | A bug invalidates the key result or makes the experiment unsafe to run as configured. |
| High | A concrete error can materially distort the measurements, comparisons, or conclusions. |
| Medium | A real issue has limited scope or a documented workaround. |
| Low or Info | A minor issue or an observation worth preserving. |

The gate checks finding structure and source coordinates. Every valid Critical or High finding blocks that bundle. The executor receives the blockers and a new set of independent auditors reads the repaired source. A failed required check also initiates a repair. The experiment becomes blocked when its audit-cycle limit is reached without a passing bundle. Medium and Low findings remain in the audit artifacts.

## Execution gate

1. An independent preflight audit clears the candidate for bounded correctness and sanity checks.
2. Checks run through the same owned job runner and timeout controls as the main experiment. GPU checks count against the campaign and experiment budgets.
3. A fresh release audit reviews the checked source. An optimization candidate receives its own preflight checks, benchmark and numerical equivalence comparison, and fresh release audit. If the optimization fails any gate, the audited reference is available.
4. The gate records the source inventory and content fingerprint, the approved entry point and arguments, the required-check status, and any unresolved blocker counts. Restarting verifies the frozen files before reusing the approval.

Generated recipes run with the local execution account's permissions. For live campaigns, use an account and working directory scoped to the required code, models and datasets. A review is evidence of engineering checks within its scope. Claim strength follows the scientific evidence and can remain exploratory after the engineering checks pass.

## Recipe contract

| Environment variable | Use |
| --- | --- |
| `RESEARCH_SOURCE` | Read bundled files from the source snapshot. |
| `RESEARCH_JOB_DIR` | Store generated artifacts for the current attempt. |
| `RESEARCH_RESULT` | Write a JSON object with finite scientific metrics. Required checks record `{"passed": true}`. |
| `RESEARCH_CHECKPOINT` | Save checkpoints for recovery. |
| `RESEARCH_HEARTBEAT` | Update the heartbeat file when the experiment declares heartbeat monitoring. |

The working directory is the job directory. Bundled files stay unchanged throughout testing and execution. Keep benchmark commands and checks small enough to retain a meaningful GPU budget for the main workload.

Experiment recipes receive a minimal runtime environment. Run them under a
trusted, scoped research account. Process ownership and `CUDA_VISIBLE_DEVICES`
control cooperative recipes on the selected host. Host-level isolation and
device enforcement require the operator's container or job scheduler.
