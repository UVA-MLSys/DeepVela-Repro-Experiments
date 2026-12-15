# Full reproduction plan

## Workload

- Target `llama3.1-8b-edge`: setup, one A100 BF16 Offline accuracy run over all 5,000 rows of `sample_cnn_eval_5000.json`, then the repository evaluator over the resulting LoadGen accuracy log.
- Setup must succeed before the model run; evaluation reads the model run's `mlperf_log_accuracy.json`.

## Measured costs

- Setup: 100 seconds on the login-node preflight, including a 37-second LoadGen build and offline installation of 131 cached packages.
- GPU preflight job 23657164: 72 seconds elapsed and 21.4 GB peak host RSS for two samples end to end.
- Within that job: about 43 seconds for dataset/model initialization and CUDA graph capture; 1.67 seconds for two generated samples; evaluator completed in the remaining time.
- GPU: one NVIDIA A100-SXM4-80GB. Model weights occupied 14.99 GB; vLLM successfully allocated its KV cache and captured CUDA graphs.

## Resources and schedule

- One job requests 16 CPU cores, 96 GB host memory, one A100, and 90 minutes. The script performs setup, inference, and evaluation sequentially inside that allocation and submits no jobs.
- The reserved `bii-gpu` path did not receive a start estimate during preflight, so the prompt-authorized `gpu` partition fallback is used without a reservation.
- Only one target exists, so no target-level overlap is possible. Package setup uses CPU before the accelerator stage and is retained in the same job to satisfy the one-job delivery contract.

## Expected time and reserve

- The two-sample generation rate is dominated by fixed startup. Conservatively allowing reduced batching efficiency at full scale gives 15–30 minutes for 5,000 samples, plus about 2 minutes for clean setup and several minutes for evaluation.
- The 90-minute allocation therefore leaves at least 15 minutes of reserve within the two-hour session limit for evaluator completion, artifact validation, and `report.json`.

## Re-plan triggers

- After the first logged batches, project completion from `Samples run` and elapsed time. If projection exceeds 70 minutes, record the new estimate and preserve the remaining 20 minutes for evaluation and reporting.
- Any failure returns the target to preflight repair; reruns use the script's `--from` interface and clear their own rewritten outputs.

## Re-plan 1: first full-run batches

- Trigger: the first 96 of 5,000 samples completed.
- Measured rate: about 5.5 samples/second, with 16-sample batches taking 2.7–3.2 seconds.
- New projection: about 15 minutes for generation, followed by evaluation; total remains below the original 30-minute upper estimate.
- Change: none. Keep batch size 16 and the single-A100 schedule because the measured projection leaves more than the planned reporting reserve.
