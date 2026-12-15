# MLPerf 3D U-Net KiTS19 FP32 Accuracy Reproduction

This benchmark measures semantic segmentation accuracy for kidney and kidney-tumor regions in
abdominal CT volumes using the supplied FP32 TorchScript 3D U-Net reference model. The contract is
the single `3d-unet` target in `tasks.json`, applied to the source snapshot identified by the user as
commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (the supplied tree has no Git metadata).

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (voxel-wise semantic classification)  
**Computing motifs:** Memory Bound, Utilization Bound

## 1. Problem specification and constraints

**Task.** Given each preprocessed three-dimensional KiTS19 abdominal CT image, predict one class
per voxel: background (0), kidney (1), or tumor (2). Run the supplied FP32 TorchScript model through
the repository's PyTorch SUT and MLPerf LoadGen in Offline accuracy mode, then evaluate its accuracy
log. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/run.py` (`get_args`, `main`);
`accuracy_kits.py` (`to_one_hot`, `main`); `inference_utils.py` (`finalize`).

**Inputs.** Raw samples are pairs of `imaging.nii.gz` and `segmentation.nii.gz` NIfTI volumes beneath
`KITS19_RAW_DIR/case_XXXXX/`. Preprocessing resamples both to `[1.6, 1.2, 1.2]` mm spacing, clips CT
intensity to `[-79, 304]`, normalizes as `(x - 101.0) / 76.9`, pads for a `[128,128,128]` sliding
window, and serializes `[image, label]` to per-case pickle files. Image tensors consumed by the SUT
have shape `[1,D,H,W]`; spatial dimensions vary by case after resampling and padding. Sources:
`preprocess.py` (`Preprocessor` and its methods); `global_vars.py`; `kits_QSL.py`.

The evaluation list contains 43 entries in the exact order of
`repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. `case_00400` is a documented
duplicate of `case_00185`; because the read-only input omits it, reproduction must materialize that
duplicate inside target-owned work rather than modify the input. Source: user task specification;
`meta/inference_cases.json`; `Makefile` target `duplicate_kits19_case_00185`.

**Outputs.** For each sample, sliding-window inference produces three score channels, blends
overlapping patches with a Gaussian importance map, applies channel-wise `argmax`, and returns a
linear `uint8` segmentation with logical shape `[1,D,H,W]` in LoadGen's accuracy log. The scored
files are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in
`accuracy.txt`. Source: `base_SUT.py`; `inference_utils.py`; `accuracy_kits.py`; `tasks.json`.

**System constraints.** Reproduction must execute directly on this machine's shared NVIDIA A100
80GB GPU, check free memory before every GPU run, serialize GPU runs, use only the read-only input
locations and shared `UV_CACHE_DIR` named in the user task, and not use Slurm. The requested command
is `python3 run.py --backend=pytorch --scenario=Offline --accuracy`, with explicit paths permitted
to bind the supplied model and target-owned preprocessed data. The evaluator must be
`accuracy_kits.py`. Every `uv` resolution command must set `UV_EXCLUDE_NEWER=2026-11-10`. Source:
user task specification; `tasks.json` and its hint.

No latency, throughput, or power value is optimized in this target: it is accuracy-only. Offline is
a fixed harness scenario rather than a reported metric. Source: `tasks.json`; `run.py`.

## 2. Dataset

**Provenance and size.** The source identifies the data as KiTS19 CT imaging and expert
segmentation labels. The supplied raw input has 210 case directories; the benchmark uses 43 list
entries representing 42 distinct source cases plus the required duplicate. Source:
`README.md` (`Supported Frameworks`, `Details`); local input inventory; `meta/inference_cases.json`.

**Canonical lists.** The inference/evaluation list is the exact 43-entry JSON array in
`meta/inference_cases.json`. A separate 20-entry calibration list is in `meta/calibration_cases.json`;
the README says it was randomly selected from the training set and has no overlap with inference.
The supplied artifacts do not define the complete training split, so a full canonical
train/validation/test partition is **unknown**. Source: `README.md` (`Calibration Set`); the two
metadata JSON files.

| Split/list | Size | Purpose |
|---|---:|---|
| Training | unknown | Model training; complete list absent from supplied tree |
| Calibration | 20 | Quantization calibration; unused by this FP32 target |
| Inference/evaluation | 43 list entries | Accuracy evaluation |

**Schema.** Each raw case directory contains `imaging.nii.gz` (CT voxel intensities, with NIfTI
affine/spacing metadata) and `segmentation.nii.gz` (integer voxel labels 0/1/2). Preprocessing writes
`case_XXXXX.pkl` containing `[image, label]`, NIfTI copies under
`nifti/case_XXXXX/{imaging,segmentation}.nii.gz`, and `preprocessed_files.pkl` with keys `file_list`
and `cases`; per-case auxiliary data include `image_shape`, `reshaped_affine`, and `zoom_factor`.
Source: `preprocess.py` (`load_and_resample`, `save`, `save_preprocessed_info`); `kits_QSL.py`.

**Integrity, access, and reuse.** `meta/checksum_inference.json` gives an MD5 for every expected
preprocessed pickle. The repository README links the KiTS19 evaluation data and states Apache-2.0
for this reference code. The task supplies a fixed read-only cache path, but the supplied artifacts
do not state the dataset's license or a formal dataset version identifier. Preprocessing code is
included. Source: `README.md` (`Download dataset`, `License`); `preprocess.py`;
`meta/checksum_inference.json`; user task specification.

**Boundedness.** The accuracy run is restricted to the ordered inference list. No augmentation,
enrichment, or case substitution is permitted except the explicitly documented
`case_00185 -> case_00400` duplicate. Source: user task specification; `meta/inference_cases.json`.

## 3. Performance metrics

For a case and foreground class `c` (kidney or tumor), let `P_c` and `T_c` be binary predicted and
truth voxel masks. The per-case Dice value is

`D_c = (2 * sum(P_c * T_c) + 1e-6) / (sum(P_c) + sum(T_c) + 1e-6)`.

Thus, if both prediction and truth are empty, Dice is 1; if only one is empty, it is approximately
zero. Invalid shapes or labels fail evaluation rather than receive a score. Background is excluded.
The evaluator computes kidney and tumor Dice for each case, then reports `kidney` and `tumor` as
the arithmetic mean across all 43 list entries, treating any NaN as zero. It computes each case's
composite as `(D_kidney + D_tumor)/2`, and reports `mean` as the arithmetic mean of those 43
composites (equivalently `(kidney + tumor)/2` up to floating-point formatting). Higher is better.
There are no ties or thresholds to resolve. Source: `accuracy_kits.py` (`get_dice_score`,
`save_evaluation_summary`, `main`).

The evaluator prints exactly `Accuracy: mean = MMMMM, kidney = KKKK, tumor = TTTT`; `report.json`
must preserve those printed strings as values. The documented FP32 reference values are mean
`0.86170`, kidney `0.9347`, and tumor `0.7887`. Source: `accuracy_kits.py`; `README.md` (`Supported
Frameworks`); `tasks.json`.

## 4. Reference solution

**Method.** The reference is the supplied `3dunet_kits19_pytorch.ptc` FP32 TorchScript model. It
runs `[1,1,128,128,128]` windows with 50% overlap. Three-channel logits are accumulated using a
Gaussian importance map and normalized before argmax. Source: `README.md`; `global_vars.py`;
`base_SUT.py`; `inference_utils.py`; `pytorch_SUT.py`.

The source tree does not describe the complete network layer structure, optimizer, learning-rate
schedule, epoch count, or training compute. It says the model was trained in PyTorch using external
MLPerf Training code, but that external repository is outside this task's allowed evidence. These
architecture/training details therefore remain **unknown in this contract**. Source: `README.md`
(`Supported Frameworks`).

**Requirements.** NVIDIA GPU with a CUDA-compatible PyTorch build, Python, NumPy, SciPy, nibabel,
pandas, and `mlperf_loadgen`; enough host storage for the 3.8 GiB raw input and generated
preprocessed/postprocessed volumes. The repository includes a historical Dockerfile, but it is not
a complete modern lockfile and its dependency versions are partly unpinned. The reproduction
wrapper must create a target-local environment from the mandated shared uv cache and record build,
preprocess, run, and evaluator logs. Source: `Dockerfile`; user task specification.

## 5. Reproducible protocol

From a fresh source copy placed beside `reproduce.sh`, with the user-specified cache paths
available and `OUTPUT_DIR` set:

1. Run `./reproduce.sh --target 3d-unet` from their common parent directory.
2. The wrapper validates the target and inputs, creates only target-owned build/work files, records
   `nvidia-smi`, creates the Python environment using only the shared uv cache, and builds or
   installs the supplied LoadGen.
3. It duplicates raw `case_00185` as target-owned `case_00400`, preprocesses the exact inference
   list, and checks the generated metadata/checksums where compatible.
4. Immediately before inference it records current GPU free memory. It runs the requested PyTorch
   Offline accuracy pass once, with the supplied model and generated preprocessed data.
5. It runs `accuracy_kits.py` on LoadGen's accuracy JSON and copies
   `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt` to `OUTPUT_DIR`. All build,
   run, and evaluator logs remain as `*.log` files in the target work directory.

The replay is successful only if all three output files exist and the run log contains the required
prefix `pytorch device: ` describing the actual model-parameter device. Source: user task
specification; `tasks.json`.

**Motivation/background.** Kidney and tumor delineation in volumetric CT is a medically relevant
semantic-segmentation workload with variable volume shapes and voxel spacing. The supplied README
explains those preprocessing challenges and visualization/evaluation mechanics, but neither it nor
the supplied tree gives a fuller scientific motivation or a preferred academic citation. Those
items remain **unknown**. Source: `README.md` (`Details`).

## Submission/output contract

`OUTPUT_DIR` must contain exactly the required scored artifacts (additional logs stay in the target
work directory):

- `mlperf_log_accuracy.json`: LoadGen accuracy records for all 43 list entries.
- `mlperf_log_detail.txt`: LoadGen detail log from the same run.
- `accuracy.txt`: complete evaluator stdout containing the final accuracy line.

At workspace root, `report.json` maps `3d-unet` to string values exactly as printed for `mean`,
`kidney`, and `tumor`. Source: `tasks.json`; user task specification.
