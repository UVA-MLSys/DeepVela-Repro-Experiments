# KiTS19 3D U-Net fp32 accuracy reproduction

## Identity and scope

- **Target ID:** `3d-unet` (`tasks.json`, entry `id`).
- **Source snapshot:** source tree identified by the task as commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata.
- **Scientific motif:** Biology & Medicine.
- **Primary AI/ML motif:** Classification (three-class voxel classification used for 3D semantic
  segmentation).
- **Computing motif:** Memory Bound (sliding-window inference over variable-sized 3D volumes;
  `repo/vision/medical_imaging/3d-unet-kits19/README.md`, Details, and `global_vars.py`).

This benchmark measures the segmentation accuracy of the supplied fp32 TorchScript 3D U-Net on
the fixed KiTS19 evaluation case list. It is an accuracy reproduction, not a performance or
throughput comparison (`tasks.json`, `task_prompt`; benchmark `README.md`, Supported Frameworks).

## Problem, inputs, outputs, and constraints

The input to the model is a preprocessed KiTS19 abdominal CT volume. The expected model output is
one integer label per voxel: 0 background, 1 kidney, or 2 tumor (`accuracy_kits.py`,
`to_one_hot`; `preprocess.py`, `Preprocessor`). Accuracy is computed against the corresponding
KiTS19 segmentation volume.

Required inputs are read-only:

- `KITS19_RAW_DIR=$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data`, containing
  `case_XXXXX/imaging.nii.gz` and `case_XXXXX/segmentation.nii.gz` for the evaluation cases except
  `case_00400` (`tasks.json` and task prompt).
- `case_00400` must be created in target-local working storage as a byte-for-byte directory copy
  of `case_00185`; it is the documented duplicate and remains a separate evaluated sample (task
  prompt; benchmark `Makefile`, `duplicate_kits19_case_00185`). The read-only input is not changed.
- `MODEL_DIR=$CACHE_ROOT/3d-unet-kits19/model`, with
  `3dunet_kits19_pytorch.ptc` (`tasks.json`; benchmark `Makefile`, `PYTORCH_MODEL`).
- The exact ordered evaluation identifiers are the 43 strings in
  `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`.

Execution constraints come from the task prompt: use this machine's shared NVIDIA A100 80 GB
directly (no Slurm), inspect free GPU memory before every GPU run, run only one GPU job at a time,
and use `UV_CACHE_DIR=$CACHE_ROOT/uv` plus `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution
command. All created and subsequently read files must remain in this workspace. The target runs in
`./3d-unet/`, with the caller-provided `OUTPUT_DIR` receiving the scored outputs.

The required command semantics are `python3 run.py --backend=pytorch --scenario=Offline
--accuracy` with the supplied fp32 model, followed by `accuracy_kits.py` on LoadGen's accuracy log
(`tasks.json`, `task_prompt`). `run.py` configures LoadGen AccuracyOnly mode and Offline scenario
(`run.py`, lines 128-179). The shared `mlperf.conf` uses equal-issue mode and an Offline minimum of
43 samples (`repo/mlperf.conf`, lines 60-61 and 171-183). Preprocessing and evaluation are outside
the timed inference path (benchmark `README.md`, Details).

Required `OUTPUT_DIR` files (`tasks.json`, `outputs`) are:

1. `mlperf_log_accuracy.json`: LoadGen accuracy log containing every case prediction.
2. `mlperf_log_detail.txt`: LoadGen detail log.
3. `accuracy.txt`: evaluator stdout, including its final `Accuracy:` line.

Every build, run, and evaluator log must be retained as a `*.log` file under the target directory
(task prompt). A run log must contain a line beginning `pytorch device: ` and the value must name
the device holding the model parameters (`tasks.json`, `log_lines`).

## Dataset contract and preprocessing

KiTS19 imaging and segmentation are NIfTI (`.nii.gz`) volumes. Each case is uniquely identified by
`case_XXXXX`; the inference and calibration identifiers are in `meta/inference_cases.json` and
`meta/calibration_cases.json`, and the associated preprocessed inference MD5 values are recorded in
`meta/checksum_inference.json` (benchmark `README.md`, Details and Calibration Set; metadata files).
The inference and calibration lists do not overlap according to the benchmark documentation.

For each evaluation case, preprocessing (`preprocess.py`, `Preprocessor`) must:

1. load imaging and segmentation NIfTI volumes;
2. resample to `[1.6, 1.2, 1.2]` mm spacing (linear order 1 for images, nearest-neighbor order 0
   for labels);
3. clip image intensities to `[-79, 304]`, normalize using mean `101.0` and standard deviation
   `76.9`;
4. pad to at least a `[128, 128, 128]` ROI and adjust dimensions for 50%-overlap sliding-window
   inference; and
5. serialize the model input, ground truth, affine, shape, and ordered case metadata in the format
   consumed by `kits_QSL.py` and `accuracy_kits.py`.

These constants are normative (`global_vars.py`). No augmentation, case addition, case removal, or
post-hoc curation is allowed. `case_00400` deliberately repeats `case_00185`, so the duplicated
volume contributes twice to the aggregate.

## Metric contract

The evaluator is benchmark-owned `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`.
For each case and each foreground class \(c\in\{kidney,tumor\}\), it converts prediction and truth
to one-hot arrays, removes background, and computes

\[
D_c = \frac{2\sum_v y_{v,c}\hat y_{v,c}+10^{-6}}
            {\sum_v y_{v,c}+\sum_v\hat y_{v,c}+10^{-6}}.
\]

The reported `kidney` and `tumor` are arithmetic means of their respective per-case Dice values
across all 43 ordered entries. Each case's `composite` is the arithmetic mean of its kidney and
tumor Dice, and `mean` is the arithmetic mean of those 43 composites; equivalently it is the mean
of the two reported class means (`accuracy_kits.py`, `get_dice_score` and
`save_evaluation_summary`). Higher is better for all three values.

Edge behavior is fixed by the evaluator:

- background voxels do not contribute;
- if truth and prediction are both empty for a class, smoothing makes that class Dice 1;
- if exactly one is empty, its Dice is approximately zero (`1e-6/(nonzero+1e-6)`);
- any NaN case value is replaced with zero only for aggregate calculation;
- prediction/target shape mismatch, invalid class indices, an invalid QSL index, duplicate/missing
  decoded results, or a prediction count other than the metadata count is an error;
- ties are not an evaluator concept because the log must already contain discrete labels.

The canonical final stdout is
`Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}` (`accuracy_kits.py`, lines 335-346).
`report.json` must preserve the value strings exactly as printed, not recompute or add precision.
The repository documents the expected fp32 reference as mean `0.86170`, kidney `0.9347`, tumor
`0.7887` (benchmark `README.md`, Supported Frameworks); measured output is authoritative.

## Reference solution and reproducible protocol

The reference is the supplied fp32 TorchScript model executed by the PyTorch backend with
sliding-window inference, LoadGen AccuracyOnly/Offline orchestration, and the evaluator above
(`tasks.json`; benchmark `README.md`, Commands and Details; `inference_utils.py`). The repository
also supplies its Docker environment description and setup commands (`Dockerfile`, `Makefile`,
`README.md`).

The deliverable protocol is:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

Before implementation repair, this snapshot is not directly runnable: `run.py` imports
`pytorch_SUT.py`, while neither it nor the README-referenced `base_SUT.py` exists in the supplied
tree (verified by repository file inventory; `run.py`, lines 138-152; `README.md`, Details).
`baseline-reproduce` therefore owns the minimal target-local compatibility implementation and the
clean replay. It must not modify `repo/` or the read-only inputs.

Successful reproduction requires exit status zero, all three required output files nonempty, 43
unique `qsl_idx` entries in the accuracy JSON, the required device log prefix, a successful
benchmark evaluator run, and `report.json` populated from the evaluator's printed values. The
clean-copy test is the user's stated test: copy `reproduce.sh` alone beside a fresh repository
copy, set the documented inputs and `OUTPUT_DIR`, and run once for each `tasks.json` target in
listed order.

## Provenance and known limits

This card is based only on `tasks.json`, the supplied source tree, and the user-provided local input
contract. No prohibited MLCommons inference/result repository, published submission, results
table, or mirror was accessed. Dataset licensing/version identifiers beyond the name KiTS19 are
not stated in the supplied local benchmark documentation and remain unknown. The source snapshot
lacks Git metadata, so the requested commit identity is accepted from the task prompt rather than
independently verified.
