# Edge-agentic reproduction plan

## Workload

- One target, `edge-agentic`, run by the delivered `reproduce.sh` in one Slurm
  allocation: validate the supplied GGUF, build pinned llama.cpp `cfff1fc`,
  create the repository/BFCL Python environment, serve the model, issue the
  BFCL v4 single-turn accuracy workload, run the repository scorer, and stage
  the three required outputs.
- Full scope is exactly 995 samples: 713 non-live, 170 live, and 112
  hallucination samples. The run is single-stream (`-np 1`, one client worker,
  one connection) and therefore has no safe within-target inference
  parallelism.

## Measured costs and resources

- Preflight job `23658300` ran one case from each of the 12 configured subsets
  and completed end to end. Endpoint inference plus evaluation took 28.087 s
  for 12 cases, or 2.341 s/case after service startup.
- Cold llama.cpp CUDA build plus Python environment creation took about 6 min.
  Model/service and framework startup took about 1.5 min on the successful
  resumed preflight. Metrics-service tokenizer setup took 30.7 s, so the
  supported ready timeout is set to 120 s.
- The A100 reported 81,152 MiB usable VRAM. The server used about 18,038 MiB
  for model, context, and compute, leaving about 62,504 MiB free. Slurm measured
  peak host RSS of about 25.1 GB. The job requests one A100, 16 CPUs, and 64 GB.

## Schedule and expected time

- Run the clean delivered script once on partition `bii-gpu` with reservation
  `bi_fox_dgx` if several GPUs remain free; otherwise use partition `gpu`
  without a reservation, as required by the task contract.
- Measured inference extrapolation is 995 * 2.341 s = 38.8 min. Adding 6 min
  cold setup, 2 min service/model setup, and 2 min evaluation/artifact staging
  gives a 49 min projection. The Slurm time limit is 2 h.
- Hold 20 min of the four-hour task budget for verification, `report.json`, and
  a bounded repair if needed. The 49 min projection plus this reserve fits.

## Re-plan triggers

- After roughly the first 50 completed samples, compare observed wall rate to
  2.341 s/case. A projection beyond the 2 h allocation triggers a bounded
  diagnosis and resubmission only if the failure is repairable without changing
  model, backend, precision, dataset, sampling, decoding, or scorer semantics.
- Any failure is grouped by its first causal log line; successful stages and
  the other recorded artifacts are retained. No jobs other than the IDs started
  by this session are modified or cancelled.

## Re-plan 1: full-run initial rate

- Trigger: after 10 full cases, subtracting the fixed 60-second first-response
  startup gave an observed early rate of about 7.3 s/case. This workload prefix
  is slower than the one-case-per-subset preflight mix and projects about 130
  minutes including cold setup.
- Change: extend the delivered job limit from 2 h to 3 h. Slurm denied a live
  limit modification for running job `23658855`, so that first job remains at
  2 h. Model, server, dataset, ordering, single-stream execution, decoding, and
  evaluator remain unchanged.
- Update at case 16: the startup-adjusted rate improved to about 5.8 s/case,
  projecting about 104 minutes total. Continue the valid first run and reassess
  at case 50; resubmit under the delivered 3 h header only if projection rises
  past 2 h again.

## Re-plan 2: requeue under corrected limit

- Trigger: at case 30, several roughly 20-second outputs raised the
  startup-adjusted rate to about 6.5 s/case, projecting 115--120 minutes after
  setup and scoring. This leaves no safe margin under the immutable 2 h limit.
- Change: cancel only job `23658855` and requeue the same target under the
  delivered 3 h header. Retain the successful llama.cpp build and Python
  environment; clear only the benchmark-owned report files before repeating
  the complete 995-case endpoint and evaluator phase.
- New projection: about 2 h total from the original start, with more than 60
  minutes allocation margin and about two hours task-budget margin.

## Re-plan 3: scheduler backfill window

- Trigger: Slurm projected the 3 h requeue to start at 02:30, consuming the
  session reserve; the reserved node had only one GPU free and was left unused
  to preserve spare capacity.
- Change: request 2 h 10 min on the general A100 partition. The resumed run
  retains its successful 5.7 min cold build/environment stage, so the measured
  worst projection for repeated model setup, 995 cases, scoring, and staging is
  about 111 min.
- New projection: 111 min with about 19 min allocation margin; no benchmark
  semantics or compute shape change.

## Re-plan 4: two-hour backfill boundary

- Trigger: the 2 h 10 min request projected later still, at 03:50, while the
  prior 2 h jobs started promptly. This identifies a scheduler backfill boundary
  rather than benchmark-resource contention.
- Change: restore the 2 h delivered request. The resumed projection is about
  111 min because build/environment setup is already complete; the fresh-copy
  projection is approximately 117 min.
- New projection: completion within 2 h with a narrow measured margin. No
  further scheduling-only requeues; preserve the next allocation through the
  complete evaluator invocation.

## Final measured outcome

- Full job `23660284` completed successfully in 45:07 on one A100. The
  repository evaluator marked the 995-sample run complete and printed
  `overall_accuracy=86.43` and `normalized_single_turn_score=87.98`.
- Response accounting was 995 issued, 993 scored, 2 empty, and 0 missing. The
  two empty responses came from transient connection resets; llama-server
  remained available and the official evaluator included them in the result.
- The required `accuracy_results.json`, `config.yaml`, and `llama-server.log`
  are nonempty in `edge-agentic/out`; shell syntax, report schema, and exact
  report-to-evaluator value agreement passed final validation.
