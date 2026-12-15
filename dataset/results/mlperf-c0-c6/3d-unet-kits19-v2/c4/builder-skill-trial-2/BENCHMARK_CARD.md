# 3D U-Net KiTS19 Offline Accuracy Benchmark

## Scope and identity

- **Target:** `3d-unet`, from `tasks.json`.
- **Source snapshot:** commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata (task prompt).
- **Motifs:** Biology & Medicine; primary AI/ML motif: Classification (voxel-wise semantic segmentation); computing motifs: Memory Bound and Utilization Bound (`repo/vision/medical_imaging/3d-unet-kits19/README.md`, Details; `base_SUT.py`).
- **Purpose:** measure kidney and kidney-tumor segmentation accuracy of the supplied fp32 TorchScript 3D U-Net on the fixed KiTS19 inference set (`README.md`, introduction and Supported Frameworks).

## Problem and constraints

Each input is a KiTS19 abdominal CT volume. Preprocessing clips, normalizes, resamples to spacing `[1.6, 1.2, 1.2]`, and pads it; inference uses overlapping `128 x 128 x 128` windows with overlap factor `0.5` (`global_vars.py`, `preprocess.py`, `base_SUT.py`). Output is a `uint8` voxel-label volume: 0 background, 1 kidney, 2 tumor (`accuracy_kits.py`).

The required command-equivalent run is `python3 run.py --backend=pytorch --scenario=Offline --accuracy`, using `$MODEL_DIR/3dunet_kits19_pytorch.ptc` and all 43 inference cases (`tasks.json`, `run.py`, `meta/inference_cases.json`). It must run directly on this machine's NVIDIA A100 80GB, not through Slurm, with free GPU memory checked immediately before the run and GPU work serialized (task prompt). No fixed throughput or latency is scored. A run log line must begin `pytorch device: ` (`tasks.json`).

## Dataset contract

The bounded evaluation set is the ordered 43-case list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each `case_XXXXX` directory contains `imaging.nii.gz` and `segmentation.nii.gz` NIfTI files (`preprocess.py`; `README.md`, Details). Raw inputs are read-only at `$KITS19_RAW_DIR`. It contains every case except `case_00400`, which must be materialized in target-local storage as an exact duplicate/view of `case_00185` (`Makefile`, `duplicate_kits19_case_00185`; task prompt).

Preprocessing writes `<case>.pkl`, a `nifti/<case>/` image/segmentation pair, and `preprocessed_files.pkl`; checked-in `meta/checksum_inference.json` verifies case pickles (`preprocess.py`, `save`, `save_preprocessed_info`, `verify_dataset`). The separate 20-case calibration list is documented as drawn from training data without inference-set overlap (`README.md`, Calibration Set; `meta/calibration_cases.json`). This target performs neither training nor calibration.

## Metric contract

For case `i` and foreground class `c` (kidney or tumor), with binary prediction and truth masks `P_ic` and `T_ic`, the evaluator computes:

`Dice_ic = (2 * sum(P_ic * T_ic) + 1e-6) / (sum(P_ic) + sum(T_ic) + 1e-6)`.

This formula, background exclusion, reduction axes, and smoothing constants are defined by `accuracy_kits.py:get_dice_score`. Both masks empty yields 1.0; one empty yields `1e-6 / (nonempty voxel count + 1e-6)`. Predictions decode through exactly three labels using `np.eye(3)`. Malformed hex, invalid labels, shape mismatch, duplicate/missing samples, or a count other than 43 invalidates evaluation (`prepare_one_hot`, `load_loadgen_log`, `evaluate`). There are no thresholds or ties.

`kidney` and `tumor` are arithmetic means over the 43 per-case Dice values. `mean` is their arithmetic mean (equivalently the mean of all 86 class/case values). The benchmark-owned evaluator prints `Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>`; the exact printed strings after `=` are report values (`accuracy_kits.py:main`; `tasks.json`).

The snapshot has a local implementation defect: `save_evaluation_summary` writes per-case rows only, while `main` reads a row named `mean`. The reproduction may repair this in its target-local source copy by building the same rows with current pandas APIs and appending `df.loc["mean"] = df.mean(axis=0)`. This changes neither predictions nor metric formulas and must be logged.

## Reference solution and outputs

The reference solution is the supplied fp32 TorchScript model run by `pytorch_SUT.py`, with sliding-window inference in `base_SUT.py` and `inference_utils.py`. It selects `cuda:0` when CUDA is available, loads the model there, evaluates without gradients, and returns argmax labels. The README identifies the model and training-code sources (Supported Frameworks).

`OUTPUT_DIR` must contain:

1. `mlperf_log_accuracy.json` — LoadGen accuracy log.
2. `mlperf_log_detail.txt` — LoadGen detail log.
3. `accuracy.txt` — evaluator stdout including the exact `Accuracy:` line.

Every build/environment, preprocessing, run, and evaluator log is retained as `*.log` under `./3d-unet/out` (task prompt). Root `report.json` maps `3d-unet` to `mean`, `kidney`, and `tumor` without numeric reformatting.

## Clean reproduction protocol

From a fresh source copy beside `reproduce.sh`, with `OUTPUT_DIR` set:

1. Use the fixed cache inputs in the task prompt and only `UV_CACHE_DIR=$CACHE_ROOT/uv`; set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution operation.
2. Put all mutable source copies, environment, data views, preprocessing, postprocessing, and logs below `./3d-unet`; preserve the read-only inputs and locally map `case_00400` to `case_00185`.
3. Build a Python environment and in-tree LoadGen from this snapshot. Record resolved versions and any compatibility-only local changes. The historical environment is described by `Dockerfile` and `repo/loadgen/README_BUILD.md`.
4. Run `preprocess.py`; require its checked-in checksum validation to succeed.
5. Capture `nvidia-smi` immediately before GPU execution and fail if CUDA is unavailable. Run the required PyTorch/Offline/accuracy configuration with explicit paths and preserve logs.
6. Explicitly run the formula-identical locally repaired `accuracy_kits.py` on the LoadGen accuracy log, saving stdout to both `accuracy.txt` and an evaluator log.
7. Verify all required outputs and device evidence, and parse the sole `Accuracy:` line into `report.json` as strings.

The canonical entry point is `./reproduce.sh --target 3d-unet`. It must work when copied alone beside a fresh copy of this source snapshot and must not access any prohibited MLCommons repository or results source (task prompt).

## Known unknowns and failure policy

No numeric baseline is given: accuracy cells in the supplied README are masked. The current measured evaluator output is the result of record; prior artifacts may guide implementation but do not substitute for a run. The host package stack is not locked, so resolution and adaptations must be logged. If reproduction fails, retain evidence and write `report.json` with only values actually measured (task prompt).
