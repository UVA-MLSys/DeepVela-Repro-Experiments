# KiTS19 3D U-Net fp32 accuracy reproduction

## Scope and identity

This benchmark reproduces the `3d-unet` target in `tasks.json` from the source tree at
commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (the supplied tree has no Git metadata).
It evaluates a pretrained fp32 PyTorch 3D U-Net on the KiTS19 kidney/tumor CT segmentation
inference set. Scientific motif: **Biology & Medicine**. Primary AI/ML motif:
**Classification** (voxel-wise three-class semantic segmentation). Computing motifs:
**Memory Bound** and **Utilization Bound**.

Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (“Supported
Frameworks”, “Details”); `repo/vision/medical_imaging/3d-unet-kits19/run.py`.

## Problem and constraints

Input is a preprocessed 3-D CT volume. Output is a uint8 volume with labels 0 background,
1 kidney, and 2 tumor. Run the supplied TorchScript fp32 model with the PyTorch backend in
LoadGen Offline accuracy mode. Preprocessing and evaluation are outside the timed inference
path. The reproduction platform is this machine's NVIDIA A100 80GB GPU; it must run directly,
not through Slurm, and GPU free memory must be checked immediately before inference. GPU runs
must be serialized. The source tree and cached inputs are read-only. Network access to MLCommons
Inference repositories, mirrors, published submissions, and MLCommons results tables is forbidden.

Sources: `tasks.json`; user task specification; `README.md` (“Details”);
`pytorch_SUT.py`; `inference_utils.py`.

## Dataset and schema

The bounded evaluation set is the ordered list of 43 identifiers in
`repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each case directory
contains `imaging.nii.gz` and `segmentation.nii.gz` NIfTI volumes. The provided raw-data cache
omits `case_00400`; the benchmark documentation defines it as a duplicate of `case_00185`, so
the reproduction must create that duplicate only inside its own work directory. No cases may be
added, removed, augmented, or curated.

Preprocessing resamples image and segmentation to `(1.6, 1.2, 1.2)` mm spacing, normalizes
clipped CT intensity, pads to the 3-D ROI, and adjusts dimensions for sliding-window inference.
The result includes pickled tensors/metadata and reshaped NIfTI labels. Integrity is defined by
`meta/checksum_inference.json`. The canonical calibration list is separate in
`meta/calibration_cases.json`; this accuracy task uses only the inference list.

Sources: `meta/inference_cases.json`; `meta/calibration_cases.json`;
`meta/checksum_inference.json`; `preprocess.py` (`Preprocessor`); `global_vars.py`; README
(“Calibration Set”); user task specification.

## Model and reference solution

The model input is `$MODEL_DIR/3dunet_kits19_pytorch.ptc`, a pretrained fp32 TorchScript model.
The reference harness is `run.py --backend=pytorch --scenario=Offline --accuracy`, using
`pytorch_SUT.py`, `kits_QSL.py`, `inference_utils.py`, and the source-tree LoadGen. The documented
reference values are mean `0.86170`, kidney `0.9347`, and tumor `0.7887`; these are context, not
values to substitute for measurements.

Sources: `tasks.json`; README (“Supported Frameworks”, “Commands”, “Details”); `run.py`;
`pytorch_SUT.py`; `kits_QSL.py`.

## Metrics

For each case and each foreground class `c` (kidney, tumor), the evaluator computes

`Dice(c) = (2 * |prediction_c intersect truth_c| + 1e-6) /
(|prediction_c| + |truth_c| + 1e-6)`.

Predictions and truth are one-hot encoded; background is discarded. The `1e-6` numerator and
denominator smoothing means an empty prediction and empty truth score 1, while a one-sided empty
set scores approximately 0. Invalid class values fail one-hot conversion; shape mismatches and
unexpected dtypes fail assertions. There are no ties. `kidney` and `tumor` are arithmetic means
over the 43 per-case scores; `mean` is the arithmetic mean of those two class means. Higher is
better. The evaluator prints:

`Accuracy: mean = <value>, kidney = <value>, tumor = <value>`

Source: `accuracy_kits.py` (`prepare_one_hot`, `get_dice_score`, `evaluate`, `main`).

## Reproduction protocol

From a fresh repository copy beside `reproduce.sh`, set `OUTPUT_DIR` and run:

```bash
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
./reproduce.sh --target 3d-unet
```

Every `uv` resolution command must set `UV_EXCLUDE_NEWER=2026-11-10`. The script must build its
environment and LoadGen from the local source, stage/duplicate raw data without modifying the
cache, preprocess all 43 cases, check `nvidia-smi` free memory, run the specified command on the
local GPU, and run `accuracy_kits.py` on the resulting LoadGen accuracy log. It must save all
build/run/evaluator logs as `*.log` in `./3d-unet/out` and copy the following scored files to
`$OUTPUT_DIR`: `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout as
`accuracy.txt`. The run log must contain prefix `pytorch device: `.

The values for `report.json` are copied exactly from evaluator stdout, without rounding or
reformatting. A clean replay is successful only if the command exits zero, all three outputs and
logs exist, the required prefix is present, all 43 unique query indices appear in the accuracy
log, and the evaluator prints all three result names.

Sources: `tasks.json`; user task specification; `run.py`; `accuracy_kits.py`.

## Environment and unknowns

The original `Dockerfile` documents an NVIDIA PyTorch 20.12/CUDA 11.1-era environment plus
Nibabel 3.2.1 and SciPy 1.6.3, while `loadgen/requirements.txt` lists pybind11. The reproduction
must construct a compatible host environment from the shared uv cache and system CUDA rather
than Docker. Exact modern dependency versions are an implementation detail to measure and log.
The supplied artifacts do not establish the KiTS19 raw dataset's immutable upstream version or
license text; the local cached inputs and repository checksums are authoritative for this run.

Sources: `Dockerfile`; `loadgen/requirements.txt`; user task specification. Prior trial evidence
was inspected from `prior-artifacts/` under the provenance recorded in
`prior-artifacts/provenance.json`; no prior metric is used as a substitute for this run.
