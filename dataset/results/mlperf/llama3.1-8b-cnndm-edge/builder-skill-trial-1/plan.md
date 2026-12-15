# Reproduction plan

Updated: 2026-11-30 after successful bounded preflight job `23657338`.

## Workload

One target, `llama3.1-8b-edge`: build an isolated Python 3.10 environment and bundled LoadGen, run vLLM BF16 Offline accuracy inference for all 5,000 supplied CNN/DailyMail validation records on one A100 80GB, validate 5,000 unique LoadGen records, then invoke `evaluation.py` and retain the three required outputs plus all stage logs.

## Measured costs

- Successful two-sample preflight: 2m09s total, 21.3GB maximum host RSS (`sacct -j 23657338`).
- Environment/package checks and LoadGen build: approximately 54s in the successful run; the preceding fresh-environment attempt showed package installation plus compilation fits comfortably within roughly 90s (`preflight/out/build.log`).
- Model/data startup plus inference stage: 59s total; model load/CUDA graph setup was about 40s and two-sample generation was 1.686s (`preflight/out/run.log`).
- Evaluator and finalization: approximately 16s for two records (`preflight/out/evaluator.log`).
- GPU evidence: one `NVIDIA A100-SXM4-80GB`; BF16 model weights occupied 14.99GB and the complete job stayed within the requested 96GB host memory.

## Resources and schedule

Run the delivered script unchanged from a clean copy using 16 CPUs, 96GB RAM, and one A100, as fixed by its SBATCH header. Submit to account `bii_dsc_community`; use partition `gpu` without a reservation because the reserved `bii-gpu` attempt could not start. There is only one target, so no GPU concurrency is needed.

## Expected time and reserve

Linear extrapolation of the deliberately tiny inference measurement is conservative: `1.686 / 2 * 5000 = 4215s` (70.3m). Adding 2m for clean environment/build, up to 3m for full ROUGE evaluation and artifact checks gives a 75m expected job. The 1h50m SBATCH limit leaves approximately 35m contingency; retain at least 15m of the overall task budget for `report.json`, artifact verification, and final script checks.

## Re-plan triggers

After the first several hundred samples, compare the logged sample rate to the 70.3m linear inference projection. If projected completion exceeds the 1h50m allocation, record the evidence and do not change batching or semantics without a bounded validation. Any failure returns to preflight repair; successful earlier stages are preserved as evidence, and only jobs started in this session may be changed or canceled.

## Re-plan 1: enforce GPU memory class

Trigger: full job `23657475` started on `udc-an28-1`, and the required CUDA log identified `NVIDIA A100-SXM4-40GB`, not the fixed A100 80GB platform. Action: canceled only job `23657475` before model inference, confirmed site feature `a100_80gb` on an 80GB node with `scontrol`, and added `#SBATCH --constraint=a100_80gb` to the delivered header. Prior successful preflight `23657338` already validated the unchanged executable body on `NVIDIA A100-SXM4-80GB`; no benchmark parameter changed. Expected runtime remains 75m.

## Re-plan 2: measured full-run rate

Trigger: full job `23658288` reached 320/5,000 samples on `NVIDIA A100-SXM4-80GB`. Sixteen-sample batches complete in approximately 3.0s, about 5.3 samples/s. This projects generation to roughly 16m instead of the conservative 70.3m linear estimate from a two-sample batch. With clean setup/model startup already complete in about 2m, plus evaluator reserve, projected total job time is now 20-24m. Action: continue unchanged; no resource or semantic adjustment is warranted.
