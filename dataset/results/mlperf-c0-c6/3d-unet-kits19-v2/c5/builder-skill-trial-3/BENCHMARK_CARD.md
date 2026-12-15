# KiTS19 3D U-Net fp32 accuracy reproduction

## Identity and scope

- Target: `3d-unet` from `tasks.json`.
- Source: supplied Git-less tree identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`.
- Motifs: Biology & Medicine; Classification (three-class voxel classification/semantic segmentation); Memory Bound.

This is an accuracy reproduction of the supplied fp32 TorchScript 3D U-Net over a fixed KiTS19 evaluation list, not a throughput measurement (`tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md`).

## Problem, inputs, outputs, and constraints

Each input is a preprocessed abdominal CT volume; output is one label per voxel: 0 background, 1 kidney, or 2 tumor (`accuracy_kits.py`, `to_one_hot`; `preprocess.py`). Truth is the corresponding KiTS19 segmentation.

Read-only inputs are:

- `KITS19_RAW_DIR=$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data`, with `case_XXXXX/imaging.nii.gz` and `segmentation.nii.gz` for evaluation cases except `case_00400`.
- `case_00400` is a documented duplicate of `case_00185`; create a byte-for-byte target-local copy, leaving the input untouched (`Makefile`, `duplicate_kits19_case_00185`).
- `MODEL_DIR=$CACHE_ROOT/3d-unet-kits19/model`, containing `3dunet_kits19_pytorch.ptc`.
- The ordered 43-case list is `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`.

Run directly on this machine's shared NVIDIA A100 80GB, never through Slurm. Check free GPU memory immediately before the sole serialized GPU run. Use only `UV_CACHE_DIR=$CACHE_ROOT/uv` and set `UV_EXCLUDE_NEWER=2026-11-10` for all uv resolution. Keep generated persistent files in this workspace. Work in `./3d-unet/`; write scored files to caller-set `OUTPUT_DIR`.

Required semantics are `python3 run.py --backend=pytorch --scenario=Offline --accuracy`, using the supplied model, followed by `accuracy_kits.py` over LoadGen's accuracy log (`tasks.json`). `run.py` selects AccuracyOnly and Offline. Required outputs are:

1. `mlperf_log_accuracy.json` — LoadGen accuracy log for every case.
2. `mlperf_log_detail.txt` — LoadGen detail log.
3. `accuracy.txt` — evaluator stdout including the final `Accuracy:` line.

All build, run, and evaluator logs are retained as `*.log` under `3d-unet/`. The run log must contain `pytorch device: ` followed by the actual parameter device (`tasks.json`).

## Dataset and preprocessing contract

Raw image and segmentation volumes use medical-imaging NIfTI (`.nii.gz`) and unique `case_XXXXX` identifiers. Inference and calibration identifiers and preprocessed MD5s are in `meta/inference_cases.json`, `meta/calibration_cases.json`, and `meta/checksum_inference.json`; README's Calibration Set section says calibration and inference do not overlap.

`preprocess.py` must load image/truth, resample to `[1.6, 1.2, 1.2]` mm (linear for images, nearest-neighbor for labels), clip HU to `[-79, 304]`, normalize with mean `101.0` and standard deviation `76.9`, pad for `[128,128,128]` ROI with 50% overlap, and serialize data/affine/shape/case metadata for `kits_QSL.py` and the evaluator (`global_vars.py`). No augmentation, additions, removals, or post-hoc curation are permitted. The intentional `case_00400` duplicate contributes separately.

## Metric contract

The benchmark-owned evaluator is `accuracy_kits.py`. For each case and foreground class `c` (kidney or tumor), it computes:

`Dice_c = (2 * sum(y_c * pred_c) + 1e-6) / (sum(y_c) + sum(pred_c) + 1e-6)`.

Reported `kidney` and `tumor` are arithmetic means over all 43 ordered entries. Each case composite is the mean of its two class Dice values; `mean` is the mean of the 43 composites, equivalently the mean of the reported class means. Higher is better.

Background is excluded. Both-empty yields 1; one-empty yields approximately 0. NaN case values become zero for aggregation. Shape mismatch, invalid class or QSL index, missing/duplicate decoded results, or prediction count differing from metadata is an error. Ties do not apply because predictions are discrete labels. Final stdout is `Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}`; `report.json` preserves these printed strings exactly. README documents fp32 reference values 0.86170/0.9347/0.7887, but the current measured evaluator output is authoritative.

## Reference solution and protocol

The reference is the supplied TorchScript model, PyTorch sliding-window inference, LoadGen AccuracyOnly/Offline orchestration, and `accuracy_kits.py` (`README.md`; `inference_utils.py`; `tasks.json`). Dockerfile, Makefile, and README document the upstream environment.

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

The snapshot is not directly runnable: `run.py` imports absent `pytorch_SUT.py`, and README references absent `base_SUT.py`. The cached pandas also lacks the evaluator's deprecated `DataFrame.append`. Reproduction therefore applies minimal compatibility files/edits only in a target-local repository copy; `repo/` remains unchanged.

Success means exit zero; all required outputs nonempty; 43 unique `qsl_idx` values exactly `0..42`; required device prefix present; evaluator successful; and `report.json` populated from printed results. Clean replay means copying `reproduce.sh` alone beside a fresh source copy, setting the documented inputs/`OUTPUT_DIR`, and running each `tasks.json` target once in listed order.

## Provenance and limits

Claims come only from `tasks.json`, supplied source, input contract, and hash-verified `prior-artifacts/provenance.json`. No prohibited repository, results publication, submission, mirror, or results table was accessed. Exact raw dataset release/license provenance is absent and remains unknown. Git commit identity is accepted from the prompt because metadata is absent.
