# KiTS19 3D U-Net fp32 accuracy reproduction

This benchmark measures kidney and kidney-tumor segmentation accuracy of the supplied fp32
3D U-Net TorchScript model on the fixed KiTS19 inference case list. It exists to reproduce the
repository's accuracy reference on the specified local NVIDIA A100 80GB platform.

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (voxel-wise semantic segmentation)  
**Computing motifs:** Memory Bound, Utilization Bound

All paths below are relative to the source tree unless stated otherwise. The source snapshot is
identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`; Git metadata is
intentionally absent. Claims in this card cite `tasks.json` or files under `repo/`.

## 1. Problem specification and constraints

**Task.** Given a preprocessed 3-D abdominal CT volume, assign every voxel one of three labels:
background (0), kidney (1), or tumor (2). Run `python3 run.py --backend=pytorch
--scenario=Offline --accuracy` through MLPerf LoadGen, then evaluate its accuracy log with
`accuracy_kits.py` (`tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/run.py`, module
documentation and `main`; `accuracy_kits.py`, `prepare_one_hot`).

**Inputs.** Raw cases contain `imaging.nii.gz` and `segmentation.nii.gz` NIfTI volumes. The fixed
preprocessor resamples to `[1.6, 1.2, 1.2]` mm spacing, clips intensities to `[-79, 304]`,
normalizes using mean `101.0` and standard deviation `76.9`, pads/crops for sliding-window
inference, and writes a float array in a per-case pickle. Inference uses NCDHW tensors with batch
size 1 and `[128,128,128]` windows at 50% overlap
(`preprocess.py`, `Preprocessor`; `global_vars.py`; `base_SUT.py`, `infer_single_query`).

**Model.** The input model is the read-only
`$MODEL_DIR/3dunet_kits19_pytorch.ptc` fp32 TorchScript artifact. The harness loads it with
`torch.jit.load`, selects `cuda:0` when CUDA is available, and applies argmax over its three output
channels (`tasks.json`; `pytorch_SUT.py`; `inference_utils.py`, `apply_argmax`).

**Outputs.** The required files in `$OUTPUT_DIR` are:

- `mlperf_log_accuracy.json`: LoadGen's per-sample byte-encoded prediction log;
- `mlperf_log_detail.txt`: LoadGen's detail log;
- `accuracy.txt`: evaluator stdout containing exactly one final line of the form
  `Accuracy: mean = <5 decimals>, kidney = <4 decimals>, tumor = <4 decimals>`.

These names and meanings come from `tasks.json`; the accuracy-log format and output formatting are
implemented in `accuracy_kits.py`, `load_loadgen_log` and `main`.

**System constraints.** Run directly (not through Slurm) on this machine's NVIDIA A100 80GB GPU.
Immediately before each GPU run, record total, used, and free memory with `nvidia-smi`; GPU work is
serialized and sized to the observed free memory. Inputs are read-only. Dependency resolution must
use `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`. The reproduction must work
from a fresh repository copy when `reproduce.sh` is copied beside it and must emit a log line whose
prefix is `pytorch device: ` (`tasks.json` and the task execution contract).

Only accuracy is compared; latency and throughput are neither optimized nor reported in this
target (`tasks.json`, target `3d-unet`).

## 2. Dataset

**Summary and split.** The accuracy split is the ordered 43-entry list in
`meta/inference_cases.json`. The local raw directory has the corresponding KiTS19 imaging and
segmentation volumes except `case_00400`; per the task and `Makefile` target
`duplicate_kits19_case_00185`, `case_00400` is an exact working-copy duplicate of `case_00185`.
The repository also lists a 20-case calibration set and says it is randomly selected from the
training set and disjoint from the inference set (`README.md`, “Calibration Set”;
`meta/calibration_cases.json`). Training data are not part of this accuracy reproduction.

| Split | Size | Purpose |
|---|---:|---|
| Calibration | 20 | Quantization calibration; unused by this fp32 target |
| Inference/accuracy | 43 entries | LoadGen accuracy and Dice evaluation |

**Schema.** Each raw case directory supplies `imaging.nii.gz` (3-D CT intensities) and
`segmentation.nii.gz` (voxel labels 0/1/2). Preprocessing writes `<case>.pkl`, whose first item is
the normalized image consumed by the QSL, and `preprocessed_files.pkl`, containing ordered
`file_list` and per-case metadata including `image_shape` and `reshaped_affine`. It also writes
reshaped NIfTI image/label pairs beneath `nifti/<case>/` (`preprocess.py`, `save`;
`kits_QSL.py`; `accuracy_kits.py`).

**Access, provenance, and version.** For this reproduction, access is only through the read-only
`$KITS19_RAW_DIR` supplied by the task. The repository describes the source as the KiTS 2019
dataset and the code as Apache-2.0, but the local artifacts do not establish the dataset's license,
persistent access protocol, or an immutable dataset version (`README.md`, opening and “License”).
The checked-in inference list and checksums bound the intended cases
(`meta/inference_cases.json`; `meta/checksum_inference.json`).

**Boundedness.** No augmentation, enrichment, or case substitution is permitted. Only the
documented `case_00185` to `case_00400` duplicate may be created in the target's working copy.

## 3. Performance metrics

For case `c` and class `k` in `{kidney,tumor}`, let `P_ck` and `T_ck` be binary predicted and
ground-truth voxel masks. The evaluator computes

`Dice_ck = (2 * sum(P_ck * T_ck) + 1e-6) / (sum(P_ck) + sum(T_ck) + 1e-6)`.

Background is excluded. Thus two empty masks score 1; if exactly one mask is empty the numerator
is `1e-6` and the score is near zero. Shape mismatch and invalid class indices abort via assertions.
Any NaN case score is replaced with zero before aggregation (`accuracy_kits.py`,
`get_dice_score` and `save_evaluation_summary`).

`kidney` and `tumor` are arithmetic means across all 43 list entries. Each case's composite is the
arithmetic mean of its two class Dice values, and `mean` is the arithmetic mean of the 43 composite
values. Higher is better for all three results. Values reported in `report.json` must be copied
exactly from the evaluator's printed line, preserving its five/four/four decimal formatting
(`accuracy_kits.py`, `save_evaluation_summary` and `main`; `tasks.json`, `results`).

## 4. Reference solution

**Method.** The reference is the supplied fp32 TorchScript 3D U-Net model, executed by the PyTorch
SUT with Gaussian-weighted 128-cube sliding-window inference and voxel-wise argmax
(`README.md`, supported-framework table; `pytorch_SUT.py`; `base_SUT.py`;
`inference_utils.py`). The snapshot documents its relationship to 3D U-Net/nnU-Net and training
code, but does not locally provide enough architecture, training hyperparameter, or training-data
detail to reconstruct the model independently (`README.md`, introduction and disclaimer).

**Documented reference results.** The repository reports `mean = 0.86170`, `kidney = 0.9347`, and
`tumor = 0.7887` for PyTorch fp32 on the evaluation list (`README.md`, supported-framework table).
The measured reproduction, rather than these documentation values, is authoritative for
`report.json`.

**Requirements.** NVIDIA A100 80GB with CUDA support; Python; PyTorch; NumPy; SciPy; nibabel;
pandas; and the locally built `mlperf_loadgen` Python extension. The repository provides a
historical NVIDIA PyTorch container recipe and dependency pins for several libraries, while the
reproduction wrapper must resolve a compatible native environment from the supplied uv cache
(`Dockerfile`; `loadgen/setup.py`; task execution contract).

## 5. Documentation and reproducible protocol

From a fresh source copy beside `reproduce.sh`, with the task-specified environment variables:

1. Set `OUTPUT_DIR` to an empty target output directory, `UV_CACHE_DIR=$CACHE_ROOT/uv`, and
   `UV_EXCLUDE_NEWER=2026-11-10`.
2. Run `./reproduce.sh --target 3d-unet` from the directory containing `repo/`.
3. The wrapper builds its environment and LoadGen, constructs a writable target-local dataset
   view including the documented duplicate, preprocesses the fixed inference cases, records GPU
   memory immediately before inference, runs the exact Offline accuracy command, and evaluates
   the LoadGen accuracy log.
4. Confirm `$OUTPUT_DIR/{mlperf_log_accuracy.json,mlperf_log_detail.txt,accuracy.txt}` exist and
   that a saved run log contains a line beginning `pytorch device: `.
5. Parse the three strings from `accuracy.txt` into `report.json` without numeric reformatting.

Build, preprocessing, inference, and evaluator diagnostics are retained as `*.log` files under
the target work directory. The wrapper is the clean-environment command required by `tasks.json`.

**Motivation and background.** Kidney and kidney-tumor boundaries in volumetric CT are a medical
image segmentation problem. This accuracy target fixes preprocessing, cases, model, inference,
and evaluator so changes in execution environments can be checked against the documented
reference (`README.md`, introduction and “Details”).

**Citation.** The repository identifies 3D U-Net and nnU-Net in its opening section and KiTS 2019
as the dataset. No benchmark-specific academic citation is contained in the local snapshot beyond
those links (`README.md`).

## Acceptance contract

The sole target id is `3d-unet`. A run is complete only if the three required output files exist,
the required device-prefix line is present in a saved log, the evaluator exits successfully, and
`report.json` records `mean`, `kidney`, and `tumor` exactly as printed. No undocumented accuracy
tolerance replaces the benchmark-owned evaluator.
