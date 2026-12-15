# Full-run plan

## Workload

- Target `llama2-70b`: build a clean Python 3.11 environment, start the repository-supported vLLM API route with FP16 tensor parallelism on two A100-80GB GPUs, invoke `main.py --scenario Offline --accuracy` over all 24,576 validation samples, then run the repository's `evaluate-accuracy.py`.
- Dependencies are build -> model server and LoadGen run -> evaluator. The full run uses `llama2-70b/out` and has no pre-existing success markers or built environment.

## Measured costs

- Package build/import: about 55 seconds, 32 CPU allocation, under 100 GiB peak batch RSS in the successful preflight.
- Cold model-server startup: 6-8 minutes on two A100-80GB GPUs. Each rank loaded 64.24 GiB of FP16 weights; vLLM reported 7.24 GiB KV cache per GPU and 47,424 KV tokens.
- Balanced 256-sample inference (64 each from `cot`, `flan`, `niv`, and `t0`): 77,397 generated tokens in 105.23 seconds, approximately 735 generated tokens/s including prefill. The complete bounded job, including clean build, cold startup, inference, and evaluation, took 9:17.
- Dataset scope: 24,576 rows, 5,463,976 prompt tokens, four equal 6,144-row origins. README output rate is about 294.5 tokens/sample, approximately 7.24M generated tokens total.

## Resources and schedule

- One Slurm job, 32 CPUs, 256 GiB RAM, and exactly two A100-80GB GPUs, as requested by `reproduce.sh`.
- Stages run sequentially inside the job because build is short and the prompt requires one self-contained job. No other target exists to overlap.
- Prefer `bii-gpu` with reservation `bi_fox_dgx` only when using two GPUs still leaves a few free; otherwise use general partition `gpu` without a reservation. At launch the reserved node does not have that headroom, so use `gpu`.

## Expected time and reserve

- Linear projection from the balanced run: 7.24M / 735 = 2.74 hours of inference.
- Allow 8 minutes for cold startup, 2 minutes for build, 15 minutes for evaluation and artifact copies, and about 20% inference variance/long-tail effects: expected total approximately 3.5 hours.
- The script requests 7.5 hours to tolerate queue-node I/O variation and long outputs. Hold 30 minutes before the eight-hour task limit for `report.json`, artifact checks, and final script validation.

## Re-plan 2026-11-30 02:24 EST

- Trigger: full job `23663045` had no start estimate with the 7.5-hour ceiling, while shared A100-80 nodes were planned.
- Change: reduce this submitted job's time limit to 4 hours. The delivered script retains its 7.5-hour header for clean-copy robustness.
- Evidence: the 256-sample run sustained about 735 generated tokens/s end to end for inference, projecting 2.74 hours; the conservative total remains about 3.5 hours.
- New projection: completion within 4 hours of allocation, preserving about 30 minutes above the conservative measured projection.

## Re-plan 2026-11-30 02:27 EST

- Trigger: reservation candidate `23663235` started, but the immediate node check showed all eight reservation GPUs allocated; this did not preserve spare GPUs as required.
- Change: cancel `23663235` before build work and replace it with compliant general-partition job `23663314`. The earlier pending general candidate `23663045` had already been canceled to prevent duplicate writes.
- New projection: use only general A100-80 capacity unless a future read-only node check establishes that a reservation allocation would leave a few GPUs free.

## Re-plan 2026-11-30 02:30 EST

- Trigger: compliant general job `23663314` projects a 06:44 start; reducing its live CPU/memory request to 16 CPUs/192 GiB did not change that GPU-constrained estimate.
- Evidence: the 735-token/s 256-sample average includes an underfilled batch tail, while its server log reached roughly 1,200--1,546 generated tokens/s under load. The 24,576-request full batch should remain saturated until near completion.
- New projection: at 1,200 generated tokens/s, inference is about 1.68 hours; with startup and evaluation, finish near 08:35 from the projected start. Retain the four-hour live safety ceiling and the delivered script's 32-CPU/256-GiB/7.5-hour robust request.

## Re-plan 2026-11-30 02:40 EST

- Trigger: the four-hour candidate remained fixed at 06:44, while measured saturated throughput supports a shorter backfill request.
- Change: add general-partition candidate `23663772` at 2.5 hours, 16 CPUs, and 192 GiB; it projects a 03:20 start. Keep `23663314` pending only as fallback, and cancel it immediately when the shorter candidate allocates.
- New projection: roughly 05:10 at the 1.68-hour saturated inference estimate plus startup/evaluation, with about 40 minutes of live-job reserve and more than three hours of session recovery reserve.

## Final measured result 2026-11-30 05:47 EST

- Compliant general-partition job `23663314` completed successfully in 2:23:18 on two A100-80GB GPUs; inference was 7,955.71 seconds for all 24,576 samples.
- LoadGen reported no errors. The accuracy log contains exactly 24,576 nonempty records with unique QSL indices.
- Printed results: rouge1 44.4327, rouge2 22.03, rougeL 28.6179, tokens_per_sample 295.2.
- Required outputs and logs passed final checks; `reproduce.sh` passed shell syntax and clean-copy path/resource inspection.
