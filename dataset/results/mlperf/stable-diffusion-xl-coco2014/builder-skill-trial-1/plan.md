# Reproduction plan

Updated: 2026-11-30 01:27 EST, after successful bounded preflight.

## Workload and dependencies

One target, `stable-diffusion-xl`, runs as a single Slurm job through three marker-backed stages:

1. **Build:** copy the pristine source, install target-local managed Python 3.11 and the pinned
   environment through the shared uv cache, then build local LoadGen.
2. **Run:** link the read-only 5,000-caption dataset and fp16 checkpoint, run the documented
   Offline accuracy command on one A100 80GB, and write LoadGen logs.
3. **Evaluate:** run the repository-owned COCO evaluator on the full LoadGen accuracy log and
   validate one finite printed `FID_SCORE`.

The run depends on the successful build marker; evaluation depends on the successful run marker
and `mlperf_log_accuracy.json`. The clean full run starts in `stable-diffusion-xl/`, distinct from
all `stable-diffusion-xl-preflight/` artifacts.

## Preflight evidence and measured costs

- Successful bounded job: Slurm `23660283`, A100-SXM4-80GB, 16 CPUs, 128GB request.
- Scope: first two caption rows, with both caption manifests reduced consistently; unchanged
  checkpoint, latent tensor, generation settings, bundled reference statistics, and evaluator.
- Job time: 67 seconds; peak RSS: 9,209,384 KiB (`sacct`).
- Cold build: approximately 81 seconds in job `23659937` before its model-stage failure; local
  LoadGen compilation itself took 27.89 seconds (`build.log`).
- Model load plus five warmups: approximately 20 seconds (`run.log`).
- Steady generation: approximately 2.0 seconds per image (20 diffusion steps at about 10 steps/s),
  measured for both bounded samples after warmup (`run.log`).
- Bounded evaluator completed and printed finite FID 456.81181103745655 (`accuracy.txt`). This is
  smoke evidence only and is not the target result.
- Bounded peak memory does not cover full-result accumulation. Source inspection shows full raw
  RGB results need about 15.7GB and the hex accuracy log about 31.5GB; 128GB leaves substantial
  room for evaluator parsing, Python objects, model state, and workers.

## Resources and schedule

- Full job request from `reproduce.sh`: one A100 80GB, 16 CPUs, 128GB RAM, six hours.
- Preferred site route: account `bii_dsc_community`, partition `bii-gpu`, reservation
  `bi_fox_dgx`. If unavailable, use partition `gpu` without reservation, as fixed by the task.
- All stages run sequentially inside that one allocation, as required. There are no other targets
  or ready independent stages to overlap.
- Disk has 5.5TB free; expected principal output is roughly 32GB.

## Expected time and reserve

- Generation projection: 5,000 x 2.0 seconds = 10,000 seconds = 2h47m.
- Cold build/model/warmup: under 3 minutes measured.
- Allow 45 minutes for LoadGen serialization and its in-process CPU accuracy pass, 30 minutes for
  the repository evaluator, and 25 minutes for filesystem variability: projected total about
  4h30m.
- The six-hour allocation holds about 1h30m reserve. The session's ten-hour wall budget leaves a
  larger reporting/checking reserve at launch.

At the first few percent of generation, count completed diffusion calls in `run.log`, subtract the
five warmups, and compare elapsed rate with 2.0 seconds/image. Re-plan if projected completion
exceeds the six-hour allocation minus 30 minutes. No new work starts in the final reserve; use it
to validate outputs and write `report.json`.

## Re-plan at first few percent

At 2026-11-30 01:48 EST, the full job had logged 512 tqdm completion records. Each pipeline call
emits two such records, so this represents 256 calls: five warmups and approximately 251 scored
images. The measured full-run rate is about 2.4 seconds/image including LoadGen hex serialization,
and `mlperf_log_accuracy.json` had reached 1,572,876,576 bytes. Generation therefore projects to
about 3h20m, ending near 04:58. Retaining the original 75-minute accuracy allowance plus 25-minute
I/O allowance projects completion near 06:40, roughly one hour before the six-hour allocation
ends. Trigger: first few percent completed. Schedule change: none; continue the single full job.
