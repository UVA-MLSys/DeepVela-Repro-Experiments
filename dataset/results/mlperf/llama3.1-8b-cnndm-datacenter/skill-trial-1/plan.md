# Reproduction plan

## Workload

One target, `llama3.1-8b`: build an isolated Python 3.10 environment and MLPerf LoadGen; run the repository Offline accuracy route over all 13,368 CNN/DailyMail validation samples with Llama-3.1-8B-Instruct, vLLM, bfloat16, batch size 16, and one A100; then run the repository evaluator and publish its three required artifacts.

## Measured costs

- Input: 13,368 JSON records, 266,696,063 bytes, SHA-256 `6d066a21bd615909466885d53b664b73c5aabc32d60c1cbd03f4293de6430026`.
- Clean environment plus LoadGen build: about 74 seconds in preflight job 23657305, using 12 CPUs and less than the requested 96 GiB.
- Model startup: about 43 seconds on one NVIDIA A100-SXM4-80GB; model weights occupied 14.99 GB and vLLM reported 28,160 GPU cache blocks.
- Batched inference: 64 samples in 10.54 seconds across four batches in job 23657469, or 6.07 samples/s. Linear projection for 13,368 samples is 36.7 minutes.
- Evaluation and artifact handling: at most about 14 seconds for 64 samples. A conservative linear projection is 49 minutes for 13,368 samples.

## Resources and schedule

The full run is one Slurm job with one A100, 12 CPUs, 96 GiB RAM, and a 2:30 time limit. Setup, GPU inference, and evaluation run serially because the deliverable must execute every step in one job. The measured batch rate drives the single-GPU 36.7-minute inference estimate. The initial submission uses `bii-gpu` with reservation `bi_fox_dgx` if capacity is available, otherwise `gpu` without a reservation as required by the task.

## Expected time and reserve

Expected execution is conservatively 1 hour 28 minutes: 2 minutes setup, 37 minutes inference, and 49 minutes evaluation. A further 30 minutes is reserved for final artifact checks and `report.json`, for a 1 hour 58 minute plan. This fits both the script's 2:30 allocation and the overall 3-hour wall-clock limit.

## Re-plan at 2.9% complete

Full job 23657858 reached 384 samples after 24 batches totaling 70.49 seconds, or 5.45 samples/s. This projects full inference to 40.9 minutes, 4.2 minutes above the preflight estimate. Expected execution is now about 1 hour 32 minutes and remains within both the 30-minute reserve and the allocation, so no schedule or resource change is needed.

## Completion

Full job 23657858 completed successfully in 45 minutes 55 seconds. LoadGen covered all 13,368 samples without warnings or errors, and the repository evaluator reported `gen_num` 13,368.
