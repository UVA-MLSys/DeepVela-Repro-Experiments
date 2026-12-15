# GPT-J reproduction plan

## Workload and dependencies

Target `gpt-j` has three serial stages in `reproduce.sh`:

1. `build`: copy the supplied source into the target-private work directory,
   apply cache-only compatibility repairs, resolve the pinned environment from
   `UV_CACHE_DIR`, and compile LoadGen.
2. `run`: validate the 13,368-record JSON input, tokenize it, load the fp32
   GPT-J-6B checkpoint, and run LoadGen Offline AccuracyOnly on one A100 with
   beam size 4.
3. `evaluate`: run the repository evaluator path over the complete LoadGen
   accuracy log and produce `accuracy.txt`.

The stages run inside one Slurm allocation and do not submit nested jobs. Each
stage depends on the previous stage's success marker.

## Preflight measurements

Both preflights ran on an A100 80GB in Slurm jobs started by this session.

| Measurement | Evidence | Value |
|---|---|---:|
| Clean build | job 23658887, `gpt-j/preflight/build.log` | 48 s |
| 2-sample run stage | job 23658887, first preflight run log | 140.95 s total; 13.44 s generation |
| 8-sample run stage | job 23659162, `gpt-j/preflight/run.log` | 149.04 s total; 35 s generation |
| 8-sample generation rate | tqdm in `gpt-j/preflight/run.log` | 4.44 s/sample |
| Conservative generation rate | 2-sample preflight | 6.72 s/sample |
| Evaluator fixed overhead | `gpt-j/preflight/evaluator.log` | 64.04 s on 8 outputs |
| Peak host RSS | Slurm/job time evidence for job 23659162 | 34,472,896 KiB |
| Peak GPU allocation | `gpt-j/preflight/gpu_memory.log` | 71,447 MiB / 81,920 MiB |

The preflight traversed the sole input kind and complete dataset preprocessing;
only the number of LoadGen queries was reduced. It emitted all required output
types, `pytorch device: cuda:0`, and six evaluator values with `gen_num` matching
the bounded sample count.

## Resources and schedule

- Scheduler: account `bii_dsc_community`, partition `bii-gpu`, reservation
  `bi_fox_dgx`.
- Script request: 1 A100, 16 CPUs, 120 GB host memory, 30 hours.
- Parallelism: one target and one GPU process. The source processes samples
  sequentially; increasing target-level parallelism would violate the one-A100
  platform and the 71.4 GiB measured device footprint leaves insufficient room
  for a second model instance.
- Order: build, run, evaluate, report. No other target can overlap.

The eight-sample rate projects `13368 * 4.44 s = 16.49 h` of generation. The
conservative two-sample rate projects `13368 * 6.72 s = 24.95 h`. Adding two
minutes of measured startup/build overhead and allowing up to 15 minutes for
full ROUGE scoring gives a conservative expected completion of 25.2 hours.

The 30-hour allocation therefore holds about 4.8 hours in reserve for rate
variation, report extraction, artifact validation, and final clean-script checks.
The first-percent re-plan trigger occurs after about 134 generated samples; the
run log's tqdm rate will be compared with 6.72 s/sample. A sustained rate above
8.0 s/sample would project beyond the allocation after overhead and triggers a
re-plan entry here.

## Full run

Launch the delivered root `reproduce.sh` once with `--target gpt-j`, using the
untouched supplied `repo/` and empty `gpt-j/work`/`gpt-j/out` full-run paths.
The script itself performs all stages. After success, extract `report.json`
exactly from the evaluator dictionary and verify output cardinality, required
filenames, log prefix, and script syntax.

## Re-plan log

- **2026-11-30 03:16 EST — first-percent throughput trigger:** full job
  `23659741` started at 02:32 on `udc-an34-19` (A100-SXM4-80GB). Sample 134
  completed at 13:05 of generation, or 5.86 s/sample; sample 422 completed at
  about 41 minutes, or 5.83 s/sample. This projects roughly 21.7 hours of
  generation, below the 25.0-hour conservative preflight projection and within
  the 30-hour allocation. No resource or parallelism change was made. Continue
  one sequential GPU process, with projected evaluation/report completion near
  2026-12-01 00:30 EST and more than five allocation-hours in reserve.
