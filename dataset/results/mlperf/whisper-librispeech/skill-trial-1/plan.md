# Whisper large-v3 reproduction plan

## Workload

One target, `whisper-large-v3`: build an isolated Python 3.12 environment, validate the supplied model and both LibriSpeech development splits, repackage the audio with the repository's 30-second algorithm, run Offline LoadGen in accuracy mode at bfloat16 on one A100, and run the repository accuracy evaluator. Preparation produces a success marker before the accelerator run; the run marker is written only after LoadGen and the evaluator succeed.

The fixed full input contains 2,703 dev-clean and 2,864 dev-other utterances (10.509 audio hours). A metadata simulation of the unchanged repository repackaging algorithm gives 841 clean plus 792 other samples, 1,633 total.

## Measured costs

Preflight job 23659121 used 16 CPUs, one A100 80GB, about 6.2GB maximum host RSS, and completed in 3m25s. It checked every published model MD5, selected four repackaged samples from both splits, ran LoadGen, and evaluated WER. Model startup and loading took about 68 seconds after the benchmark command began. Four inference samples then took about 6.4 seconds in total, approximately 1.6 seconds/sample. The complete cached environment build took about 9 seconds; checking the 24GB model and preparing the bounded data took about 64 seconds.

## Resources and schedule

The full run is one Slurm job, as required by the task contract, requesting 8 CPUs, 48GB RAM, and one A100 80GB. It runs preparation followed immediately by inference and evaluation. The general `gpu` partition is used without a reservation because the reserved `bii-gpu` node does not have enough unplanned GPUs to leave a few free.

The measured 1.6 seconds/sample projects 44 minutes for 1,633 inference samples. Allow 15 minutes for serial repackaging and input checks, 1 minute for model startup, and 20 minutes for scheduler/filesystem variation. Projected end-to-end execution is about 80 minutes.

Re-plan at 01:11: Slurm projected the original 2h30m allocation to start at 03:10, outside the session budget. A 1h45m request still projected a 02:50 start. The measured work excluding conservative filesystem variance is about 60 minutes, so the allocation was tightened to 1h15m, retaining roughly 15 minutes over measured work and opening an earlier backfill window. Both replaced jobs were pending and had produced no work.

Re-plan at 01:15: the 1h15m job projected an even later 03:20 start, so no serial-inference schedule fits. The Offline SUT's issue callback places every query in a singleton despite a configured 800-token batch limit and 200 maximum output tokens. Batch size four is therefore being validated on the same two-split bounded workload. At unchanged output and roughly fourfold steady throughput, the full run should fit a one-hour backfill window. The successful run used only 6.2GB host RSS; allowing about 2.5GB for all decoded full-run audio, the request was also right-sized from 16 CPUs/96GB to the loader's 8 CPUs and 48GB to improve placement.

Re-plan at 01:31: batch-validation job 23660225 completed with exactly the serial smoke WER and processed four prompts in about 2.2 seconds instead of 6.4 seconds. The new projection is about 15 minutes for full inference. A 50-minute allocation covers 15 minutes inference, up to 15 minutes preparation, startup, and 19 minutes of margin.

Rate check at 01:39: full preparation completed in about three minutes with the expected 1,633 samples. The first 56 inference samples completed in about 36 seconds after engine readiness, and sample 88 completed after about 57 seconds. The sustained projection is 15–18 minutes for inference and completion near 01:55, so the 50-minute allocation is retained.

## Re-plan triggers

After the first 50 full samples, compare the measured average with 1.6 seconds/sample. A rate above 3.5 seconds/sample projects the accelerator stage beyond 96 minutes and triggers a projection update. Any failure returns to the earliest affected stage using `--from`; successful preparation is otherwise not repeated. No new run starts once only the 20-minute reporting reserve remains.
