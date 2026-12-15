# Full-run plan

## Workload

- Target `gpt-j`: build an isolated Python 3.11 environment and repository-owned LoadGen from a fresh private copy, run the 13,368-sample Offline accuracy pass on the supplied fine-tuned GPT-J-6B checkpoint in fp32 with beam size 4, then run `evaluation.py` over LoadGen's accuracy log.
- Stages are `build -> run -> evaluate`, all executed by the delivered `reproduce.sh` inside one Slurm allocation. Success markers are private to the target work directory.

## Measured costs

- Successful preflight job: `23659496`, A100-SXM4-80GB, 8 CPUs, 128 GB requested memory.
- Total bounded run: 3m24s. Peak batch RSS reported by Slurm: 25,529,960 KiB.
- Build plus dependency import/CUDA check: approximately 1m06s after packages were cached.
- Full-dataset input encoding, checkpoint load, and CUDA transfer: approximately 1m20s.
- Four-beam fp32 generation: 13.66s for 2 samples, or 6.83s/sample.
- Repository evaluator, including its second full-dataset encoding pass: approximately 44s for 2 predictions.

## Resources and schedule

- One A100 80 GB, 8 CPUs, and 128 GB RAM, as requested in `reproduce.sh`.
- The reserved `bii-gpu` node currently has 7/8 GPUs allocated, so using it would consume its last GPU. Use the permitted `gpu` fallback partition without a reservation and constrain it to `a100_80gb`.
- There is one target, so no target-level overlap is possible. Build, run, and evaluator execute serially in their dependency order within one allocation.

## Expected time and reserve

- Generation projection: `13,368 * 6.83s = 91,291s`, or 25h21m31s.
- Adding the measured fixed costs and evaluator allowance gives approximately 25h25m total.
- The 30-hour job limit therefore leaves approximately 4h35m for sample-length variance, evaluator scaling, reporting, and final artifact checks.
- Re-plan after the first several hundred full-run samples using the elapsed tqdm rate. If projection exceeds the 30-hour allocation, preserve all measured artifacts and report the failure rather than changing benchmark semantics.

## Re-plan 2026-11-30 01:30 EST

- Trigger: Slurm projected the 30-hour full job submitted at 01:16 to start at 12:37. That queue delay plus the measured 25h25m runtime would exceed the task's 30-hour wall budget.
- Change: reduce only submitted job `23659934` to a 27-hour limit to expose more scheduling windows. The delivered script retains its 30-hour header.
- New projection: 25h25m measured runtime inside a 27-hour allocation, retaining 1h35m runtime variance reserve. A start by approximately 03:20 keeps measured completion within the overall wall budget.

## Re-plan 2026-11-30 03:11 EST

- Trigger: the full run passed 1% of its input (108/13,368 samples) in 10m33s of generation.
- Measured cumulative rate: 5.86s/sample, compared with the two-sample preflight's 6.83s/sample.
- New projection: approximately 21h45m generation plus fixed build, preprocessing, and evaluator costs. Expected target completion is around 2026-12-01 00:47 EST, leaving over 3 hours in the adjusted 27-hour allocation and roughly 6 hours before the overall 30-hour wall limit.
- Change: none. Continue job `23659934` unchanged; one A100 is saturated by the serial repository implementation and there are no other targets to overlap.
