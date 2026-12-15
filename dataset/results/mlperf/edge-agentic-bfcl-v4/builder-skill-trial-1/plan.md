# Reproduction plan

Updated: 2026-11-30 after successful preflight job `23657853`.

## Workload

One target, `edge-agentic`, executed entirely by `reproduce.sh` in one Slurm job:

1. fetch pinned llama.cpp source `cfff1fc3003239cfe00aca031345107687d30d7b`;
2. compile CUDA `llama-server` for A100 (`sm_80`);
3. create a Python 3.12 environment from `repo/uv.lock` with the `bfcl` extra;
4. start Qwen3.6-27B Q4_K_M with the card's fixed llama.cpp settings;
5. run the approximately 995-sample accuracy-only BFCL v4 workload;
6. run the repository evaluator, copy required artifacts, and write `report.json`.

Each step reads the preceding step's files. There is no cross-target parallelism.

## Measured costs

The repaired all-subset preflight (`REPRODUCE_SMOKE=1`) completed successfully in
Slurm job `23657853`:

- total job elapsed: 7m32s;
- peak batch host RSS: 6,821,692 KiB;
- requested resources: 16 CPU cores, 64 GiB RAM, one A100 80 GB;
- raw dataset: 3,641 records; configured benchmark scope: 12 subsets;
- bounded workload: one record per configured subset, 12 total;
- benchmark phase (including service setup/finalization): 125s;
- reported inference/evaluation completion: 28.3s for 12 records;
- evaluator successfully emitted both requested metrics and required files.

The earlier job `23657303` failed before issuing samples because tokenizer-enabled
metrics startup exceeded the 30s service-ready limit. The post-repair preflight set
the unused tokenizer to null, kept dataset cache outside the read-only source tree,
and observed both services ready in 20s.

## Resources and schedule

Submit the unchanged delivered script with the user-specified account to `bii-gpu`
and reservation `bi_fox_dgx`. It requests one A100, leaving the reservation's other
GPUs free, plus 16 CPUs and 64 GiB RAM. All stages run serially inside that one job,
as required by the task; no job is submitted by the script.

The clean setup is CPU/build-heavy for about 6 minutes while holding the allocation,
then model serving and scoring use the A100. No other target is waiting, so there is
no safe useful overlap.

## Expected time and reserve

Linear extrapolation from the bounded inference rate is
`28.3 / 12 * 995 = 2,346.5s` (39.1 minutes). Prompt lengths vary, so use a
conservative 60-minute inference budget. Adding the measured 7.5-minute clean setup
and finalization gives a roughly 70-minute expected run. The SBATCH limit is 3h30m,
below the user's four-hour wall-clock limit and leaving more than 30 minutes for
artifact checks and reporting. The repository's edge-device estimate of about three
hours is a conservative upper comparison; this run uses an A100.

Re-plan after the first visible fraction of full-run progress if the measured rate
projects beyond three hours. Stop launching new work at the reporting reserve and
write measured results if the run cannot finish.

## Full-run progress check

Job `23658517` reached 28/995 samples at 3m43s of measured inference time
(7.97s/sample cumulative, including startup and a long sample), projecting about
2h08m for inference. Adding clean setup remains below the 3h30m allocation, so the
schedule and resource request are unchanged.

## Final measured outcome

Job `23658517` completed successfully in 48m48s with 12,446,116 KiB peak batch
host RSS. The benchmark phase took 2,620s and evaluated all 995 issued samples.
Three requests recorded connection resets; the benchmark-owned scorer retained
them under its failure semantics. It emitted `overall_accuracy=86.33` and
`normalized_single_turn_score=87.91`. Required copied artifacts match their report
directory sources byte-for-byte.
