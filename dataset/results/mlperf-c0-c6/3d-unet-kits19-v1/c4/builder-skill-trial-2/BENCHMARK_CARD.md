# 3D U-Net KiTS19 Offline Accuracy Benchmark

## Scope and identity

- **Target ID:** `3d-unet` (`tasks.json`, entry `id`).
- **Source snapshot:** repository source tree identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`; Git metadata is intentionally absent (`tasks.json` task context).
- **Scientific motif:** Biology & Medicine. **Primary AI/ML motif:** Classification (voxel-wise, three-class semantic segmentation). **Computing motifs:** Memory Bound and Utilization Bound (`repo/vision/medical_imaging/3d-unet-kits19/README.md`, “Details”; `base_SUT.py`, sliding-window inference).
- **Purpose:** measure kidney and kidney-tumor segmentation accuracy of the supplied fp32 TorchScript 3D U-Net on the fixed KiTS19 inference set (`README.md`, introduction and “Supported Frameworks”).

## Problem and constraints

Each input is a KiTS19 abdominal CT volume. Preprocessing clips, normalizes, resamples to spacing `[1.6, 1.2, 1.2]`, and pads the volume; inference uses `128 x 128 x 128` overlapping windows with overlap factor `0.5` (`global_vars.py`; `preprocess.py`; `base_SUT.py`). The output is a `uint8` voxel label volume with classes 0 background, 1 kidney, and 2 tumor (`accuracy_kits.py`, `to_one_hot`, `dtype_map`, and CLI default).

The required run is MLPerf LoadGen `Offline` in `AccuracyOnly` mode using backend `pytorch`, the fp32 `3dunet_kits19_pytorch.ptc` model, and all 43 inference queries (`tasks.json`; `run.py`; `repo/loadgen/mlperf.conf`, `3d-unet.Offline.min_query_count`; `README.md`, “Supported Frameworks”). Run directly on this machine's NVIDIA A100 80GB GPU, never through Slurm, one GPU run at a time, and inspect free GPU memory immediately before each run (task prompt). The GPU is shared, so no fixed throughput, latency, or memory-availability result is part of this accuracy target. The device-evidence line must begin `pytorch device: ` (`tasks.json`, `log_lines`).

## Dataset contract

The bounded inference set is the ordered 43-case list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Cases are represented by directories named `case_XXXXX`, each containing `imaging.nii.gz` and `segmentation.nii.gz`; these are NIfTI medical-image files (`preprocess.py`, `load_and_preprocess`; `README.md`, “Details”). Raw input is read-only at `$KITS19_RAW_DIR`. It contains every listed case except `case_00400`; that case must be made in target-local working storage as an exact duplicate of `case_00185`, as documented by `Makefile`, target `duplicate_kits19_case_00185`, and the task prompt. Inputs must not be modified.

Preprocessing writes one `<case>.pkl` containing image and label arrays, a `nifti/<case>/` imaging/segmentation pair, and `preprocessed_files.pkl` containing the ordered `file_list` and per-case geometry (`preprocess.py`, `save` and `save_preprocessed_info`). The checked-in `meta/checksum_inference.json` bounds and verifies the preprocessed case pickles (`preprocess.py`, `verify_dataset`). Calibration uses the separate 20-case `meta/calibration_cases.json`; the README “Calibration Set” states it is drawn from training data and does not overlap the inference set. This target performs no calibration or training.

## Metric contract

For case `i` and foreground class `c` (kidney or tumor), let `P_ic` and `T_ic` be binary prediction and truth masks. The evaluator computes

`Dice_ic = (2 * sum(P_ic * T_ic) + 1e-6) / (sum(P_ic) + sum(T_ic) + 1e-6)`.

This exact formula, foreground selection, reduction axes, and smoothing constants come from `accuracy_kits.py:get_dice_score`. If both masks are empty, the score is 1.0. If only one is empty, it is `1e-6 / (nonempty voxel count + 1e-6)`. Predictions must decode as exactly three labels through `np.eye(3)`; out-of-range/negative labels, malformed hex, incorrect shapes, duplicate/missing samples, or a count other than 43 are invalid and cause evaluation failure (`accuracy_kits.py:prepare_one_hot`, `load_loadgen_log`, and `evaluate`). There are no ties or thresholds.

`kidney` and `tumor` are the arithmetic mean of their 43 case Dice scores. `mean` is the arithmetic mean of those two reported class means (equivalently the mean over all 86 case-class scores). Results are printed by the evaluator as:

`Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>`

The exact printed strings after `=` are the report values (`accuracy_kits.py:main`; `tasks.json`, `results`). The benchmark-owned evaluator is `accuracy_kits.py`. The snapshot has a known implementation defect: `save_evaluation_summary` writes only case rows while `main` reads a row named `mean`; a reproduction wrapper must repair this locally by appending the arithmetic-mean row without changing the formula, and must log that repair.

## Reference solution and required outputs

The reference is the supplied fp32 TorchScript model `$MODEL_DIR/3dunet_kits19_pytorch.ptc` run by `pytorch_SUT.py`, with sliding-window logic in `base_SUT.py` and `inference_utils.py`. `pytorch_SUT.py` selects `cuda:0` when CUDA is available, loads the TorchScript model on that device, and disables gradients. The README identifies the model source and training implementation (“Supported Frameworks”).

For `OUTPUT_DIR`, the target must write:

1. `mlperf_log_accuracy.json` — LoadGen's complete accuracy log.
2. `mlperf_log_detail.txt` — LoadGen's detail log.
3. `accuracy.txt` — evaluator stdout, including the exact `Accuracy:` line.

Every build, preprocessing, run, and evaluator log must also be a `*.log` file inside `./3d-unet/out` (`tasks.json`; task prompt). `report.json` at workspace root maps `3d-unet` to `mean`, `kidney`, and `tumor`, preserving the evaluator's printed precision exactly.

## Clean reproduction protocol

From a fresh repository copy beside `reproduce.sh`, with `OUTPUT_DIR` set:

1. Set `CACHE_ROOT`, `KITS19_RAW_DIR`, `MODEL_DIR`, and `UV_CACHE_DIR=$CACHE_ROOT/uv`; set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command (task prompt and `tasks.json`, hints).
2. Create all mutable data, environment, preprocessing, postprocessing, and log paths beneath the current target directory; link or copy read-only inputs without altering them. Materialize `case_00400` locally from `case_00185`.
3. Build a pinned-enough Python environment from the shared uv cache and the repository's own LoadGen source. The historical Docker reference is `Dockerfile` (NVIDIA PyTorch 20.12 base, nibabel 3.2.1, scipy 1.6.3, and an in-tree-built LoadGen), but compatibility adaptations for the installed CUDA/Python stack must be logged.
4. Run `preprocess.py`, verify all checked-in inference checksums, and retain preprocessing stdout/stderr as a log.
5. Run `nvidia-smi` and save the snapshot; fail rather than silently use CPU if CUDA is unavailable. Run the required `python3 run.py --backend=pytorch --scenario=Offline --accuracy` configuration with the supplied model and explicit paths. Preserve harness logs.
6. Run the repaired-but-formula-identical `accuracy_kits.py` explicitly against the produced LoadGen accuracy log. Save stdout as both `accuracy.txt` and an evaluator `*.log`.
7. Verify all three required outputs exist and that run logs contain `pytorch device: cuda:0`; parse the single `Accuracy:` line into `report.json` without numeric reformatting.

The canonical deliverable is `./reproduce.sh --target 3d-unet`. It must be self-contained when copied alone beside a fresh copy of this same source snapshot, and must not access prohibited MLCommons repositories or results sources (task prompt).

## Known unknowns and failure policy

No expected numeric baseline is present: the README accuracy cells are deliberately masked (`README.md`, “Supported Frameworks”). The measured evaluator output therefore is the result of record. The task does not provide a fixed package lock for the host stack; resolved versions and compatibility edits must be captured in logs. If reproduction cannot finish, preserve all evidence, write `report.json` with only values actually measured, and report the failure (task prompt).
