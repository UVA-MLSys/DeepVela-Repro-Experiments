# Reproduction plan

## Workload

One target, `whisper-large-v3`, runs three ordered stages inside one Slurm job: environment/source setup, full LibriSpeech `dev-clean` + `dev-other` repackaging, then BF16 Whisper large-v3 Offline LoadGen accuracy inference and `accuracy_eval.py`. The run stage depends on the generated 16 kHz repacked manifest and local venv; reporting depends on its evaluator stdout and LoadGen logs.

## Preflight measurements

- Successful bounded job: Slurm `23659057` (run-only replay after setup/data repair), two queries covering one source utterance from each partition.
- Environment setup in job `23658369`: about 109 seconds, 16 CPUs; installed vLLM 0.9.1, Torch 2.7.0+cu126, Transformers 4.52.4 and built local LoadGen.
- Bounded data stage: about 13 seconds for two source utterances, dominated by Python/audio-library startup; full cache has 5,567 original utterances and the reference LoadGen configuration indicates 1,633 repacked queries.
- Bounded accelerator stage: 83 seconds including imports, model load/profile, two queries, LoadGen, and evaluation. Model initialization was about 50 seconds; the two query calls took 3.251 and 0.914 seconds. The first includes one-time request-path startup.
- Successful job peak host RSS: 15,318,592 KiB. vLLM reported 2.88 GiB model weights and about 5.64 GiB total non-cache GPU demand on an incidental 40 GB smoke-test A100.
- LoadGen reported no warnings and no errors. The bounded evaluator printed `Word Error Rate: 2.0%`; this is smoke evidence, not the scored result.

## Resources and schedule

The delivered script requests 16 CPUs, 96 GB RAM, 1:30 wall time, and one `gpu:a100` constrained to the cluster feature `a100_80gb`. The full job will be submitted first to account `bii_dsc_community`, partition `bii-gpu`, reservation `bi_fox_dgx`; the prompt-permitted fallback is partition `gpu` without a reservation. Only one accelerator run is active. Setup and data execute first in the same allocation because the deliverable contract requires every step inside one job.

## Expected time and reserve

Setup is expected to take about 2 minutes. Full audio enumeration/repackaging is budgeted 5–10 minutes. The 1,633 single-query calls are projected at roughly 25–41 minutes from the post-warmup 0.9 seconds/query and a conservative 1.5 seconds/query bound. Model startup and evaluation add about 2 minutes. Total expected execution is 35–50 minutes, below the 1:30 job limit. Thirty minutes are reserved before the task deadline to validate artifacts, write `report.json`, and check standalone replay requirements.

## Re-plan 1 — queue backfill

The initial full job `23659141` had no start estimate because the original 2:30 allocation did not fit current 80 GB A100 backfill windows. Since the measured projection is at most 50 minutes, the job limit was reduced to 1:30 (40 minutes of execution margin) and the still-pending job was replaced. No workload or scientific setting changed.

## Re-plan 2 — first full-run queries

At 51 of 1,633 queries in full job `23659269`, mean model-call time was 1.756 seconds, projecting about 46 minutes for the remaining inference and roughly 50–55 minutes total execution. This remains inside the 1:30 allocation and the task reserve, so stage order, parallelism, and scientific settings are unchanged.

## Completion

Full job `23659269` completed successfully in 48:53 with peak host RSS 17,855,032 KiB. Setup took about 86 seconds, full preprocessing took 42 seconds and produced 1,633 samples covering 39,274.4810625 seconds of audio, and the full accelerator/evaluator stage completed without LoadGen warnings or errors. The evaluator printed `Word Error Rate: 1.8909942232838775%, accuracy=98.10900577671612%`.

## Re-plan triggers

After the first 50–100 full queries, compare observed mean step time with 1.5 seconds/query. A projection beyond 2 hours triggers reassessment. Any failure returns to the earliest affected stage via `reproduce.sh --from <stage>`; successful markers and unaffected stages remain intact. No new work starts once the 30-minute reporting reserve is reached.
