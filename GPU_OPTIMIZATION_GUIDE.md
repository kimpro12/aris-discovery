# GPU optimization guide

The harness records local NVIDIA device IDs, model names, compute capability, driver, total and free VRAM, CPU cores, RAM, Python, PyTorch's CUDA build, and versions of selected acceleration packages. Device and precision detection identifies candidate kernels. Use executable checks to establish that a particular operator, dtype and library combination works in the experiment.

The executor sees the device profile during implementation. An appropriate initial experiment can start with one model, task and seed. Keep the first reference simple and inspect the resource bottleneck before proposing an optimized variant.

| Bottleneck in a representative benchmark | Candidate change |
| --- | --- |
| Repeated loading, clean forwards, or activation capture | Reuse compatible model state or cache tensors under the same cache keys, precision, conditions and sample IDs. |
| Many small intervention kernels | Batch or vectorize interventions and capture only the activations used by the analysis. |
| Host transfer or synchronization | Group device transfers, use pinned memory where measurement supports it, and avoid forcing synchronization on every sample. |
| Kernel launch overhead | Evaluate a compiled or fused path on the actual hardware. Account for warmup and compilation cost. |
| Limited free VRAM | Measure safe batch sizes, bound activation caches, and preserve per-example semantics. |
| Expensive memory traffic or attention | Test a compatible optimized attention kernel or lower precision with a scientifically relevant equivalence check. |

## Benchmark and acceptance

Use the same workloads, data, seeds, throughput units, and definitions in reference and candidate. Report measured `throughput`, `peak_vram_mb`, and named scientific metrics in each benchmark result. Compare actual scientific outputs such as paired effect vectors or causal intervention deltas. Verify GPU timing at the relevant synchronization boundary. A benchmark should fit inside the configured engineering timeout and be representative of the dominant workload. If savings over the expected workload cannot justify the engineering and profiling cost, omit the optimization and record the reason.

The harness runs benchmarks and preflight checks through the campaign job runner. The runner reserves GPU-hours before launch and bills elapsed time, including failed or cancelled jobs. The candidate must clear the independent code audits and required checks, preserve the reference's scientific outputs within configured absolute and relative tolerances, and reach the configurable throughput speedup threshold. An optional benchmark that exceeds the available budget is recorded as skipped. The harness uses the verified reference when a candidate is slower, changes results, or has unresolved blockers.

The benchmark directory preserves raw measured comparison fields, runtime and the acceptance decision. Benchmark results generated in the CPU demonstration validate the format and controller. Actual speedups and GPU sizing require measurements on the study hardware.

To compare a candidate with its reference, put correctness, sanity and
benchmark drivers in stable entrypoints that import the implementation.
The controller requires identical driver source and recipe arguments across
the comparison. It checks the equivalence metrics and rejects changed
workload metadata.
