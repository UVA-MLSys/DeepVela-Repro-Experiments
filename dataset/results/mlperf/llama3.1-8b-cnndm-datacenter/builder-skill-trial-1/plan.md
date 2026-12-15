# Reproduction plan

Written 2026-11-30 after successful bounded preflight. Target order from
`tasks.json`: `llama3.1-8b` (the only target).

## Workload and dependencies

1. In one Slurm job, create a clean Python 3.11 environment and build the supplied
   LoadGen; depends only on the fresh `repo/` copy and shared uv package cache.
2. In the same job, load the supplied model on one A100 80GB and run LoadGen
   Offline AccuracyOnly over all 13,368 records in batches of 16; depends on step 1,
   the fixed model directory, and the fixed dataset file.
3. In the same job, run the supplied evaluator over the completed accuracy log and
   write all requested outputs; depends on step 2.
4. Parse `accuracy.txt`, write `report.json`, and verify the deliverable and files.

## Measured costs

- Correctness preflight job 23657341: 2 samples, completed in 2:46; inference was
  1.792 seconds; peak host RSS 21,728,580 KiB; one A100 80GB.
- Production-batch preflight job 23657855: 16 samples, completed in 2:28;
  inference was 2.530 seconds; measured rates were about 3,710 input tokens/s and
  810 output tokens/s; peak host RSS 21,837,060 KiB; one A100 80GB.
- Model initialization loaded 14.989 GB of weights and completed model load plus
  CUDA graph capture in about 43 seconds in the production-batch preflight.
- The fixed dataset has 11,639,915 input tokens (mean 870.73, maximum 2,540).
  Generated output is capped at 1,711,104 tokens (13,368 times 128).

## Resources and schedule

The delivered job requests 16 CPU cores, 96 GB host RAM, one A100 GPU, and 2:30.
The full run is sequential inside that allocation because model execution reads the
built environment and evaluation reads the completed LoadGen log. No other target
can overlap. Closeout parsing and verification run on the login node after the job.

The reserved `bii-gpu` A100 node had 6 of 8 GPUs allocated after preflight, so using
another would not keep a few GPUs free. Per the task rule, the full run is submitted
to partition `gpu` without a reservation.

## Expected time and reserve

At the measured production-batch rates, treating input and maximum output work as
non-overlapping gives a conservative inference projection of approximately 87.6
minutes (52.3 minutes input plus 35.2 minutes output). Allow 10 minutes for clean
environment creation, model startup, LoadGen overhead, and evaluation: expected
total 100 minutes. The 2:30 allocation leaves about 50 minutes of job slack. Hold
20 minutes of the three-hour task budget for `report.json`, required-file checks,
and final clean-replay inspection.

## Re-plan triggers

After roughly 1% (134 samples), compare logged elapsed inference time to the
100-minute total projection. If projected completion exceeds the allocation or the
task budget less the 20-minute reserve, record the new projection here and apply
only a preflight-validated repair. Any failure returns to preflight; no semantics
(model, precision, data, backend, generation, scenario, or evaluator) may change.
