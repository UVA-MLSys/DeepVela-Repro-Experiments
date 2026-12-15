# KiTS19 3D U-Net Offline Accuracy Reproduction

## Identity, purpose, and scope

- Target: `3d-unet` in `tasks.json`.
- Source: the supplied `repo/` tree, identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata.
- Scientific motif: Biology & Medicine.
- Primary AI/ML motif: Classification (three-class voxel classification for semantic segmentation).
- Computing motifs: Memory Bound and Utilization Bound.
- Purpose: reproduce FP32 TorchScript 3D U-Net kidney/tumor segmentation accuracy on the fixed KiTS19 inference cases (`tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md`, Supported Frameworks).

This local contract does not authorize fetching alternate sources, models, datasets, submissions, or published benchmark results.

## Problem and constraints

Each input is a KiTS19 abdominal CT NIfTI volume. Reference preprocessing resamples, clips, normalizes, and pads it. The model assigns every voxel to background, kidney, or tumor through overlapping `128 x 128 x 128` windows. The output is one `uint8` class label per voxel (`preprocess.py`, `base_SUT.py`, `inference_utils.py`, `accuracy_kits.py`).

The canonical operation is `python3 run.py --backend=pytorch --scenario=Offline --accuracy` with the supplied `MODEL_DIR/3dunet_kits19_pytorch.ptc`, followed by `accuracy_kits.py` on LoadGen's accuracy JSON (`tasks.json`). Explicit paths and separate evaluator capture may be used without changing model, case set, inference, or metric semantics.

Fixed task constraints are: run directly on this machine's shared NVIDIA A100 80GB, never Slurm; record free memory before each GPU run; serialize GPU work; alter only this session's processes; use only the supplied read-only inputs, shared package cache, system software, and workspace-local files; set `UV_CACHE_DIR` to the supplied cache and `UV_EXCLUDE_NEWER=2026-11-10` for each `uv` resolution; do not access prohibited MLCommons repositories, mirrors, submissions, or result tables; finish within one hour. Accuracy is the objective; throughput is not reported.

## Dataset contract

The evaluation split is the ordered 43-case list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Identifiers are `case_XXXXX`; raw directories contain `imaging.nii.gz` and `segmentation.nii.gz`. The read-only root is `$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data`. `case_00400` is absent and must be represented workspace-locally as the task-documented duplicate of `case_00185` (`tasks.json` prompt; `Makefile`, target `duplicate_kits19_case_00185`). No case omission, augmentation, or alternate split is allowed.

Preprocessing writes `<case>.pkl`, `nifti/<case>/segmentation.nii.gz`, and `preprocessed_files.pkl` (`preprocess.py`; `kits_QSL.py`; `accuracy_kits.py`). Constants are mean `101.0`, standard deviation `76.9`, clipping `[-79.0,304.0]`, padding `-2.2`, ROI `[128,128,128]`, and overlap `0.5` (`global_vars.py`).

Known supplied-source defect: `global_vars.py` sets `TARGET_SPACING=None` and then rejects it. Its named checksum JSON files are also absent. The read-only prior trial records an evidence-backed repair to `[1.6,1.2,1.2]`, omission of unavailable checksum verification, successful preprocessing of all 43 cases, and measured outputs (`prior-artifacts/reproduce.sh`; `prior-artifacts/3d-unet/out/preprocess.log`; `prior-artifacts/provenance.json`). The reproduction may apply those repairs only to its workspace copy and must log them. Dataset release/version and raw checksums remain unknown in supplied evidence.

## Reference solution

The baseline is the supplied FP32 TorchScript model, loaded with `torch.jit.load` onto `cuda:0` when available (`pytorch_SUT.py`). LoadGen issues all 43 Offline accuracy samples. `base_SUT.py` performs Gaussian-weighted overlapping-window inference; `inference_utils.py` normalizes accumulated logits and selects the maximum class. The source contains harness and evaluator. `README.md` names architecture and training-code provenance, but this tree lacks the referenced training implementation and a complete hyperparameter specification.

## Metrics

For case `i` and foreground class `c` (kidney=1, tumor=2), `accuracy_kits.py:get_dice_score` computes

`Dice(i,c) = (2 * |prediction_c intersect target_c| + 1e-6) / (|prediction_c| + |target_c| + 1e-6)`.

Background is excluded. When target and prediction are both empty, the score is `1.0`. Shape/type mismatches fail assertions. Missing, duplicate, or invalid LoadGen samples fail count/index assertions. Model-logit ties use NumPy `argmax`, selecting the first maximum (`inference_utils.py`).

`kidney` and `tumor` are arithmetic means over all 43 cases after NaNs are replaced with zero. Per-case `composite` is the two-class mean; `mean` is the mean composite and therefore the mean of the reported class means. Higher is better. Output is formatted exactly as `Accuracy: mean = {mean:.5f}, kidney = {kidney:.4f}, tumor = {tumor:.4f}`. `report.json` stores those printed values as strings (`accuracy_kits.py:save_evaluation_summary/main`; `tasks.json`).

## Outputs, protocol, and acceptance

With `OUTPUT_DIR=./3d-unet/out`, `./reproduce.sh --target 3d-unet` must work when copied alone beside a fresh `repo/`, with nothing built. It must produce nonempty `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt`, plus build, preprocessing, run, GPU-preflight, and evaluator `*.log` files in `OUTPUT_DIR`. A log must contain a line beginning `pytorch device: `; because the source omits it, the workspace copy may receive a narrowly scoped logging repair (`tasks.json`; `pytorch_SUT.py`).

The script must honor external `OUTPUT_DIR`, use workspace-local environments/builds, validate inputs and all 43 cases, record `nvidia-smi` before inference, fail clearly on missing GPU/resources/outputs/log prefix, and preserve the source tree and read-only inputs. A complete run exits zero, evaluates all 43 cases on the supplied GPU/model, and root `report.json` maps `3d-unet` to `mean`, `kidney`, and `tumor` exactly as printed. No expected score is asserted by the task; prior-trial values are provenance evidence to check reproducibility, not substituted measurements.
