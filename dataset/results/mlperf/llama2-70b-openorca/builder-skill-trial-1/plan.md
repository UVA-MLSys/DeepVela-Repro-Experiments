# Full reproduction plan

Updated: 2026-12-01 after completed preflight job 23743618.

## Workload

One target, `llama2-70b`, runs two sequential stages in one Slurm job as required by the task:

1. `build`: copy the fresh `repo/` snapshot, apply the deterministic vLLM-route compatibility
   repair, create the Python 3.11 environment from `UV_CACHE_DIR`, and compile the supplied
   LoadGen.
2. `run`: start a two-GPU FP16 vLLM server, invoke the repository's `main.py` in Offline accuracy
   mode over all 24,576 validation samples, stop the server, run the repository evaluator, and
   verify/copy all required artifacts to `OUTPUT_DIR`.

The run depends on the build success marker. There are no other targets or independent stages to
overlap.

## Measured costs

- Clean environment plus LoadGen build: about 1m16s, 32 CPU cores, no meaningful GPU work
  (job 23742949 before model launch; `llama2-70b/build.log`).
- Model/server startup: about 4m on two A100 80 GB GPUs (`smoke128-slurm.log` and `server.log`).
- Four-origin smoke: 4 samples, 923 generated tokens in 22.9s; useful for correctness only
  (job 23743277).
- Saturated preflight: 128 samples (32 from each origin), 41,057 generated tokens in 71.0s,
  or 578 generated tokens/s end to end. Server steady-state windows reached about 1,000–1,625
  generated tokens/s. Peak GPU KV-cache use was 91.1%, with no CPU swap or errors
  (job 23743618; `smoke128-slurm.log`, `server.log`).
- The saturated preflight evaluator completed within the 5m41s job total and wrote all required
  outputs (`llama2-70b/out/accuracy.txt`).

## Resources and schedule

Submit the unchanged no-stage delivery path with account `bii_dsc_community`, partition
`bii-gpu`, reservation `bi_fox_dgx`, and its header request of 2 A100 GPUs, 32 CPUs, 256 GB RAM,
and 7h30m. The two GPUs run tensor parallelism; vLLM admits at most 128 sequences concurrently.
That limit is chosen from the measured 91.1% peak KV-cache use, so increasing concurrency would
risk preemption or OOM. The job leaves other GPUs on the eight-GPU node free.

## Expected time and reserve

The deliberately conservative linear projection from the saturated measurement is
`24576 / 128 * 71s = 3h47m` for inference. Continuous scheduling should avoid repeating the
128-sample tail and is therefore expected to be faster, but the schedule budgets 3h47m. Adding
clean build, model startup, LoadGen/evaluator work, and filesystem variance gives a 4h15m expected
completion. The 7h30m allocation leaves more than one hour as an explicit reserve for evaluator
completion, `report.json`, artifact validation, and one bounded diagnosis if needed.

At the first few percent of the full run, compare vLLM's logged generated-token rate and pending
request drain against the 578 token/s conservative rate. Re-plan if the projected finish exceeds
6h30m, preserving the final hour for reporting and verification.

## Re-plan: first few percent of full run

At 2026-12-01 16:49 EST, 568 samples (2.3%) had completed: 23,895 were pending and 113 were
running. From initial admission, the queue drained at about 3.0 completed samples/s while recent
generation windows averaged roughly 900 tokens/s, both above the conservative preflight planning
floor. This projects about 2h15m for remaining inference and about 2h25m through evaluation and
artifact checks.

Mixed full-workload lengths drove KV-cache use to approximately 98–100% and caused 151
recompute-mode preemptions by this checkpoint. There was no CPU swap, process error, or missing
response. Recompute preserves deterministic requests and the measured rate remains comfortably
inside the allocation, so the schedule and concurrency are unchanged. The reporting reserve is
therefore retained rather than spending time restarting a healthy measured run.

## Completion

Full job 23743940 completed successfully in 2h26m05s. LoadGen recorded all 24,576 unique QSL
indices (0 through 24,575), the evaluator exited successfully, and the required output/log checks
passed. The exact evaluator values are recorded in `report.json`.
