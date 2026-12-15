# KiTS19 3D U-Net fp32 accuracy reproduction

This benchmark measures the semantic-segmentation accuracy of the supplied fp32 3D U-Net
TorchScript model on the fixed KiTS19 inference set. It exists to make the repository's
documented kidney/tumor Dice result reproducible on the specified local NVIDIA A100 system.

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (voxel-wise semantic segmentation)  
**Computing motifs:** Memory Bound, Utilization Bound

All repository citations below refer to the supplied source tree at commit
`3fbc329939999c13d0a7b5e67fb2092287e06047` (provided without Git metadata). Task-level
constraints and artifact names come from `tasks.json` and the reproduction prompt.

## 1. Problem specification and constraints

**Task.** Given a 3-D abdominal CT image, assign each voxel one of three integer classes:
background (0), kidney (1), or tumor (2). The supplied reference uses Gaussian-weighted,
50%-overlapping `128 x 128 x 128` sliding-window inference and an argmax over the three output
channels (`repo/vision/medical_imaging/3d-unet-kits19/global_vars.py`, constants;
`inference_utils.py`, `prepare_arrays`, `get_slice_for_sliding_window`, and `apply_argmax`;
`base_SUT.py`, `infer_single_query`).

**Inputs.** Each raw case directory contains `imaging.nii.gz` and `segmentation.nii.gz`, both
NIfTI volumes (`preprocess.py`, `load_and_resample`). Preprocessing resamples to voxel spacing
`[1.6, 1.2, 1.2]` mm, clips intensities to `[-79, 304]`, normalizes with mean `101.0` and
standard deviation `76.9`, pads to at least the ROI size, and adjusts dimensions for the
sliding window (`global_vars.py`; `preprocess.py`, `preprocess_case` and
`normalize_intensity`). The QSL consumes the resulting per-case pickle and the evaluator uses
the resampled NIfTI segmentation (`kits_QSL.py`; `accuracy_kits.py`).

**Model output.** LoadGen records a linear byte stream for a `uint8` label volume with the
preprocessed case shape. `accuracy_kits.py::load_loadgen_log` reconstructs it using
`qsl_idx`, and the evaluator writes a NIfTI prediction before scoring. `qsl_idx` must be in
range and every inference case must appear exactly once; otherwise evaluation asserts.

**Required delivered artifacts.** `OUTPUT_DIR` must contain:

- `mlperf_log_accuracy.json`: LoadGen prediction log;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator standard output, including the final `Accuracy:` line.

Every build, run, and evaluator log must also be retained as a `*.log` file in
`./3d-unet/out`. The run log must contain a line beginning `pytorch device: ` (`tasks.json`).

**System constraints.** Run the PyTorch backend in Offline accuracy mode, using the supplied
fp32 `3dunet_kits19_pytorch.ptc`, directly on this machine's shared NVIDIA A100 80 GB GPU,
never through Slurm. Check free GPU memory immediately before GPU inference and run GPU work
serially. Inputs outside the workspace are read-only; package resolution must use only
`UV_CACHE_DIR=$CACHE_ROOT/uv` and set `UV_EXCLUDE_NEWER=2026-11-10`. The full reproduction has
a one-hour wall-clock limit (reproduction prompt and `tasks.json`). No latency, throughput, or
power result is optimized in this accuracy target.

## 2. Dataset

**Summary and provenance.** The local read-only KiTS19 raw-data cache contains 210 case
directories. This target is bounded to the 43 identifiers in
`repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. The cache omits
`case_00400`; the repository's `Makefile::duplicate_kits19_case_00185` documents it as a copy
of `case_00185`, so reproduction must create that duplicate only inside the target work tree.
The repository README identifies the data as the KiTS 2019 kidney-tumor segmentation dataset.

| Split | Size | Purpose and evidence |
|---|---:|---|
| Training | Unknown | Not included or fully enumerated in the supplied artifacts. |
| Calibration | 20 | `meta/calibration_cases.json`; README says these were randomly selected from training and do not overlap inference. Not used by this fp32 accuracy run. |
| Inference/evaluation | 43 | Exact ordered list in `meta/inference_cases.json`; used by preprocessing, LoadGen, and evaluation. |

**Per-case schema.** A case identifier has the form `case_XXXXX`. Raw `imaging.nii.gz` is a
3-D CT intensity volume with its affine and voxel spacing in the NIfTI header; raw
`segmentation.nii.gz` is a same-case integer label volume. Preprocessing produces
`<case>.pkl` containing the normalized image and label, `nifti/<case>/imaging.nii.gz` and
`segmentation.nii.gz`, plus `preprocessed_files.pkl` with ordered `file_list` and per-case
metadata (`original_affine`, `reshaped_affine`, `zoom_factor`, and `image_shape`)
(`preprocess.py`, `load_and_resample` and `save`; `accuracy_kits.py`, `main`).

**Access, version, and license.** For this reproduction, data access is only through the
prompt-specified read-only `KITS19_RAW_DIR`; no persistent public data URL, dataset checksum,
or dataset license is established by the supplied artifacts. The source snapshot is pinned by
commit identifier, and its preprocessing implementation carries Apache-2.0 headers. These
facts do not establish the raw dataset's license or version.

**FAIR assessment.** Instances are findable through stable case identifiers; NIfTI is a
community-standard medical-imaging format; and preprocessing code plus a pinned source commit
make the supplied local snapshot operationally reusable. Persistent open access is unknown.
The calibration and inference lists are documented as non-overlapping, while the complete
training split is unknown.

**Boundedness.** Evaluation is restricted to the exact 43-entry list and fixed preprocessing.
No augmentation, enrichment, case removal, or label modification is permitted.

## 3. Performance metrics

For each case and foreground class `c` in `{kidney, tumor}`, predictions and labels are
one-hot encoded and background is discarded. With `P_c` and `T_c` denoting predicted and true
foreground voxel indicators, the case Dice is

`D_c = (2 * sum(P_c * T_c) + 1e-6) / (sum(P_c) + sum(T_c) + 1e-6)`.

Thus two empty masks score 1; a one-sided empty mask scores approximately zero; invalid shapes,
dtypes, indices, missing cases, or missing predictions terminate evaluation with an assertion.
There are no ties after evaluation because inference uses NumPy `argmax`, whose deterministic
behavior selects the first maximal channel. NaN per-case values, should any occur, are replaced
with zero for aggregation (`accuracy_kits.py`, `get_dice_score` and
`save_evaluation_summary`; `inference_utils.py`, `apply_argmax`).

| Reported result | Exact aggregation | Direction |
|---|---|---|
| `kidney` | arithmetic mean of kidney Dice over all 43 cases after NaN-to-zero | higher is better |
| `tumor` | arithmetic mean of tumor Dice over all 43 cases after NaN-to-zero | higher is better |
| `mean` | for each case, mean of its kidney and tumor Dice; then arithmetic mean over 43 cases after NaN-to-zero | higher is better |

The evaluator prints exactly `Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}`.
This is an accuracy-only target, not a multi-objective performance benchmark.

## 4. Reference solution

**Implementation.** The reference is the repository's PyTorch/TorchScript SUT
(`pytorch_SUT.py`) connected to MLPerf LoadGen by `run.py`, `base_SUT.py`, and `kits_QSL.py`.
It loads the fp32 TorchScript model on `cuda:0` when CUDA is available and performs fixed
sliding-window inference. The supplied model is
`$MODEL_DIR/3dunet_kits19_pytorch.ptc` (124,917,156 bytes; SHA-256
`a0d14529e0a6dd0d0ec78c936502dc643d2fe601191d82cd89e66c51570ce1d4`). The README identifies
the method as 3D U-Net/nnU-Net and states it was trained using MLPerf Training code, but the
complete training configuration and training source are not present in this source snapshot.

**Documented reference results.** The repository README reports fp32 PyTorch results:
`mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887`. Reproduction results in `report.json`
must be copied exactly as printed by the actual evaluator, not copied from these expectations.

**Requirements.** NVIDIA A100 80 GB and compatible driver/CUDA PyTorch; Python packages needed
by the source include PyTorch, NumPy, SciPy, nibabel, pandas, and a Python build of the included
LoadGen. The historical container requirements are in the benchmark `Dockerfile`; the canonical
replay for this task is the self-contained `reproduce.sh`, which builds a workspace-local
environment using the shared uv cache.

## 5. Reproducible protocol

From a clean copy of the supplied repository placed beside `reproduce.sh`, with the prompt's
`CACHE_ROOT`, `KITS19_RAW_DIR`, `MODEL_DIR`, and `UV_CACHE_DIR` locations available:

1. Set `OUTPUT_DIR` to an empty writable directory.
2. Run `./reproduce.sh --target 3d-unet` from their common parent directory.
3. The script validates inputs, constructs only workspace-local build/data links or copies,
   duplicates `case_00185` as target-local `case_00400`, builds the local Python environment
   and LoadGen, preprocesses the 43 fixed cases, checks current GPU free memory, runs
   `python3 run.py --backend=pytorch --scenario=Offline --accuracy`, and runs
   `accuracy_kits.py` on LoadGen's accuracy JSON.
4. Confirm the three required output artifacts exist, all stage logs are `*.log` files, the run
   log contains `pytorch device: `, and `accuracy.txt` contains the printed results.

The script must be replayable once per target in `tasks.json` order, without a prebuilt
environment. It may not mutate `repo`, the cache, raw input data, or model directory.

**Motivation and background.** Kidney and kidney-tumor delineation in volumetric CT is a
medical-image segmentation problem. A fixed reference workload lets ML systems compare whether
an implementation preserves model accuracy while executing the irregular-volume, sliding-window
inference pipeline. The repository README states that this KiTS19 model was proposed for
MLPerf Inference submissions from 2022 onward and explains that preprocessing is needed because
the source volumes have varying shapes and voxel spacing.

**Citation status.** The README links the 3D U-Net paper and nnU-Net project, but the supplied
artifacts do not provide a complete preferred citation for this exact benchmark package or a
KiTS19 dataset paper. This remains unknown rather than inferred.

## Result report contract

After measuring the target, write:

```json
{"3d-unet":{"mean":"<exact printed value>","kidney":"<exact printed value>","tumor":"<exact printed value>"}}
```

Values are JSON strings matching the evaluator's displayed precision.
