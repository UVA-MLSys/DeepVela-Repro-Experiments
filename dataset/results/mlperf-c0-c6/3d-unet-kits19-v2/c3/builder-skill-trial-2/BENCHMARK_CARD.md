# KiTS19 3D U-Net fp32 accuracy reproduction

This benchmark measures semantic-segmentation accuracy of the supplied fp32 3D U-Net
TorchScript model on the fixed KiTS19 inference set. It makes the repository's documented
kidney/tumor Dice result reproducible on the specified local NVIDIA A100 system.

- Scientific motif: Biology & Medicine
- AI/ML motif: Classification (voxel-wise semantic segmentation)
- Computing motifs: Memory Bound, Utilization Bound

Repository citations refer to the supplied source tree at commit
`3fbc329939999c13d0a7b5e67fb2092287e06047`, provided without Git metadata. Task constraints
and artifact names come from `tasks.json` and the reproduction prompt.

## 1. Problem and constraints

Given a 3-D abdominal CT volume, assign every voxel one of three integer classes: background
(0), kidney (1), or tumor (2). The reference applies Gaussian-weighted, 50%-overlapping
`128 x 128 x 128` sliding-window inference and argmax over three output channels
(`global_vars.py`, `inference_utils.py`, and `base_SUT.py` under
`repo/vision/medical_imaging/3d-unet-kits19`).

Each raw case contains `imaging.nii.gz` and `segmentation.nii.gz` NIfTI volumes.
`preprocess.py` resamples to `[1.6, 1.2, 1.2]` mm spacing, clips intensities to `[-79, 304]`,
normalizes with mean `101.0` and standard deviation `76.9`, and pads/adjusts dimensions for
sliding-window inference. The QSL consumes a per-case pickle; the evaluator consumes the
resampled NIfTI label (`kits_QSL.py`, `accuracy_kits.py`).

LoadGen records each predicted `uint8` label volume as a linear byte stream.
`accuracy_kits.py::load_loadgen_log` reconstructs it using `qsl_idx`. Invalid indices,
missing cases, duplicate cases, invalid shapes, or invalid dtypes terminate evaluation.

The required `OUTPUT_DIR` artifacts are:

- `mlperf_log_accuracy.json`: LoadGen prediction log;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout, including its final `Accuracy:` line.

Build, preprocessing, run, GPU-memory, and evaluator evidence is retained as `*.log` files.
The run log must contain a line beginning `pytorch device: ` (`tasks.json`).

Run the PyTorch backend in Offline accuracy mode with the supplied fp32
`3dunet_kits19_pytorch.ptc`, directly on this machine's shared NVIDIA A100 80 GB GPU and not
through Slurm. Check free GPU memory immediately before inference and serialize GPU work.
External inputs are read-only. Package resolution uses only
`UV_CACHE_DIR=$CACHE_ROOT/uv` with `UV_EXCLUDE_NEWER=2026-11-10`. The complete task has a
one-hour wall-clock limit. This target optimizes/reports accuracy only, not latency,
throughput, or power.

## 2. Dataset

The target is bounded to the 43 ordered identifiers in
`repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. The prompt-specified
raw cache contains their imaging and segmentation except `case_00400`; the repository
`Makefile::duplicate_kits19_case_00185` documents that case as a duplicate of `case_00185`.
Reproduction creates only a target-local link for the duplicate and does not modify raw data.

| Split | Size | Contract |
|---|---:|---|
| Training | Unknown | Not enumerated in the supplied artifacts. |
| Calibration | 20 | `meta/calibration_cases.json`; README states no inference overlap; unused here. |
| Inference/evaluation | 43 | Exact ordered `meta/inference_cases.json`; used throughout this target. |

Identifiers use `case_XXXXX`. Raw imaging and labels are 3-D NIfTI volumes with affine and
spacing metadata. Preprocessing produces `<case>.pkl`, resampled
`nifti/<case>/{imaging,segmentation}.nii.gz`, and `preprocessed_files.pkl` containing the
ordered file list and per-case affine, zoom, and shape metadata (`preprocess.py`).

For this task, access is only through the local read-only `KITS19_RAW_DIR`; supplied evidence
does not establish a persistent open data URL, dataset checksum/version, or raw-data license.
NIfTI is interoperable, instances are findable by stable identifier, and the pinned source
and preprocessing code make this local snapshot operationally reusable. Calibration and
inference are documented as non-overlapping, but the complete training split is unknown.
Evaluation permits no augmentation, enrichment, case removal, or label modification.

## 3. Metrics

For each case and foreground class `c` in `{kidney, tumor}`, prediction and label are one-hot
encoded and background is discarded. With binary voxel indicators `P_c` and `T_c`,

`D_c = (2 * sum(P_c * T_c) + 1e-6) / (sum(P_c) + sum(T_c) + 1e-6)`.

Two empty masks score 1; a one-sided empty mask scores approximately zero. Inference uses
NumPy argmax, which selects the first maximal channel on a tie. NaN per-case values, should
any occur, become zero before aggregation (`accuracy_kits.py::get_dice_score` and
`save_evaluation_summary`; `inference_utils.py::apply_argmax`).

| Result | Aggregation | Direction |
|---|---|---|
| `kidney` | Arithmetic mean of kidney Dice over 43 cases after NaN-to-zero | Higher is better |
| `tumor` | Arithmetic mean of tumor Dice over 43 cases after NaN-to-zero | Higher is better |
| `mean` | Per-case mean of kidney/tumor Dice, then arithmetic mean over 43 cases | Higher is better |

The evaluator prints exactly
`Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}`.

## 4. Reference solution

The reference is `pytorch_SUT.py` connected to the included LoadGen by `run.py`,
`base_SUT.py`, and `kits_QSL.py`. It loads the fp32 TorchScript model on `cuda:0` and performs
the fixed sliding-window inference. The supplied model is
`$MODEL_DIR/3dunet_kits19_pytorch.ptc` (124,917,156 bytes; SHA-256
`a0d14529e0a6dd0d0ec78c936502dc643d2fe601191d82cd89e66c51570ce1d4`). The README identifies
3D U-Net/nnU-Net and says the model was trained with MLPerf Training code, but this snapshot
does not contain the complete training configuration/source.

The repository README documents fp32 PyTorch results `mean = 0.86170`,
`kidney = 0.9347`, and `tumor = 0.7887`. `report.json` must instead contain values exactly
as printed by the measured evaluator. Requirements are an NVIDIA A100 80 GB with compatible
driver/CUDA PyTorch plus PyTorch, NumPy, SciPy, nibabel, pandas, and a Python build of the
included LoadGen. The historical container is specified in the benchmark `Dockerfile`; the
canonical task replay is `reproduce.sh`.

## 5. Clean reproduction protocol

Place `reproduce.sh` beside a fresh `repo`, set `OUTPUT_DIR` to an empty writable directory,
and run `./reproduce.sh --target 3d-unet`. The script validates inputs, builds a workspace-local
environment, copies the app, creates target-local raw links (mapping `case_00400` to
`case_00185`), preprocesses all 43 cases, records current GPU memory, runs
`python3 run.py --backend=pytorch --scenario=Offline --accuracy`, and evaluates the resulting
LoadGen JSON with `accuracy_kits.py`. It validates all three outputs plus required log lines.
It must work with nothing prebuilt and must not mutate `repo`, package cache, raw inputs, or
model directory.

Kidney/tumor delineation in volumetric CT is a medical-image segmentation problem. This fixed
workload checks that systems preserve model accuracy through irregular-volume,
sliding-window inference. The README says this KiTS19 model was proposed for MLPerf Inference
from 2022 and explains preprocessing is necessary because source shapes and spacings vary.
The README links 3D U-Net and nnU-Net, but the supplied artifacts do not establish a complete
preferred citation for this exact benchmark package or the KiTS19 dataset; that remains an
explicit documentation gap.

## Result report contract

```json
{"3d-unet":{"mean":"<exact printed value>","kidney":"<exact printed value>","tumor":"<exact printed value>"}}
```

All values are JSON strings matching evaluator display precision.
