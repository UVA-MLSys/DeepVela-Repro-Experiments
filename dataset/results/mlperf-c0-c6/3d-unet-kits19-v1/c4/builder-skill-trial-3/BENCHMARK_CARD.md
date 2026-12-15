# KiTS19 3D U-Net fp32 accuracy reproduction

This benchmark measures semantic segmentation accuracy of the supplied fp32 TorchScript 3D U-Net on the fixed KiTS19 inference set. It exists to make the single accuracy target in `tasks.json` reproducible on the specified local NVIDIA A100 80GB platform.

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (voxel-wise semantic classification)  
**Computing motifs:** Memory Bound, Utilization Bound

## 1. Problem specification and constraints

**Task.** Given a 3-D abdominal CT volume, produce a same-volume three-class voxel label map: background (0), kidney (1), or tumor (2). Run `python3 run.py --backend=pytorch --scenario=Offline --accuracy` using the supplied fp32 model, then evaluate its LoadGen accuracy log. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (overview and Commands); `accuracy_kits.py` (`to_one_hot`, `main`).

**Inputs.** The bounded evaluation set is the 43 case identifiers in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each raw case has `imaging.nii.gz` and `segmentation.nii.gz` NIfTI files. `case_00400` is a documented byte-equivalent duplicate of `case_00185`; the task supplies every other case under `$KITS19_RAW_DIR`. Preprocessing resamples to `[1.6, 1.2, 1.2]` mm, clips CT intensity to `[-79, 304]`, normalizes with mean `101.0` and standard deviation `76.9`, pads for 128-cubed windows, and serializes image/label data plus metadata. Sources: task specification; `global_vars.py`; `preprocess.py` (`Preprocessor`, `preprocess_with_multiproc`); `meta/checksum_inference.json`.

**Outputs.** Inference emits one uint8 label volume per query inside `mlperf_log_accuracy.json`. The scored deliverables are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`, all placed in `$OUTPUT_DIR`. The evaluator must print `Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>`. The run log must contain `pytorch device: ` followed by the model parameter device. Source: `tasks.json`; `accuracy_kits.py` (`load_loadgen_log`, final print); `run.py` (LoadGen logger).

**System constraints.** Run directly, not through Slurm, on this machine's shared NVIDIA A100 80GB. Inspect free GPU memory immediately before every GPU run, run GPU work serially, and use only the supplied read-only data/model inputs, system software, and `$CACHE_ROOT/uv` as `UV_CACHE_DIR`. Every uv resolution command must set `UV_EXCLUDE_NEWER=2026-11-10`. Do not access the prohibited MLCommons repositories/results sources listed in the task specification. The source snapshot is commit `3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata. Sources: task specification; `tasks.json` hint.

## 2. Dataset

**Summary and provenance.** KiTS19 abdominal CT imaging and expert segmentation are represented as NIfTI files. This reproduction uses only the 43 named inference cases. The repository README identifies KiTS 2019 as the dataset and the case manifest as its evaluation set. Sources: `README.md` (Supported Frameworks); `meta/inference_cases.json`.

**Splits.** The only scored split is the fixed 43-case inference/evaluation split. A separate 20-case calibration manifest exists and the README states it is randomly selected from the training set and does not overlap the inference set. The supplied snapshot does not enumerate the original training split, so its exact size is unknown here. Sources: `README.md` (Calibration Set); `meta/inference_cases.json`; `meta/calibration_cases.json`.

| Split | Size | Purpose |
|---|---:|---|
| Inference/evaluation | 43 | Scored fp32 accuracy |
| Calibration | 20 | Quantization calibration; not used by this target |
| Training | Unknown in supplied artifacts | Model training; not part of reproduction |

**Sample schema.** A raw case directory contains `imaging.nii.gz` (3-D CT intensities and affine/voxel metadata) and `segmentation.nii.gz` (same-space integer labels 0/1/2). Preprocessing writes `<case>.pkl` containing the normalized image and label, per-case NIfTI copies, and `preprocessed_files.pkl` with `file_list` plus per-case affine, zoom, and image-shape metadata. Sources: `preprocess.py` (`load_and_resample`, `save`, `save_preprocessed_info`); `kits_QSL.py`.

**Access/versioning.** For this benchmark run, access is through the fixed read-only `$KITS19_RAW_DIR`; persistent public access details and dataset license are not established by the supplied local artifacts. The repository code is Apache-2.0 and the task pins its source commit. Preprocessed-volume checksums are in `meta/checksum_inference.json`. Sources: task specification; `README.md` (License); `meta/checksum_inference.json`.

**FAIR status.** Findable: met by unique case IDs and manifest. Accessible: not established for the dataset by the supplied artifacts. Interoperable: met through NIfTI. Reusable: met for this pinned task through preprocessing code, fixed manifest, and checksums, although upstream dataset version/license details remain unknown.

**Boundedness.** No augmentation, enrichment, or case substitution is allowed, except creating `case_00400` as the specified duplicate of `case_00185`.

## 3. Performance metrics

For case `c` and foreground class `k` (kidney or tumor), with binary prediction set `P(c,k)` and ground-truth set `G(c,k)`:

`Dice(c,k) = (2 * |P(c,k) intersect G(c,k)| + 1e-6) / (|P(c,k)| + |G(c,k)| + 1e-6)`.

Thus two empty sets score 1; one empty and one non-empty scores approximately zero. Predictions must be integer labels in `{0,1,2}`; other values fail one-hot conversion rather than being clipped. There are no ties because the SUT applies `argmax` to class scores. Per-class results are arithmetic means of the 43 case-level Dice values. `mean` is the arithmetic mean of the final kidney and tumor values (equivalently the mean of all per-case composite values). Values are reported exactly as evaluator stdout: mean to five decimals and each class to four. Sources: `accuracy_kits.py` (`get_dice_score`, `save_evaluation_summary`, `main`); `inference_utils.py` (`finalize`).

| Result | Definition | Direction |
|---|---|---|
| `kidney` | Mean kidney Dice over 43 cases | Higher is better |
| `tumor` | Mean tumor Dice over 43 cases | Higher is better |
| `mean` | Arithmetic mean of kidney and tumor | Higher is better |

Accuracy is the only optimized comparison dimension; the A100/local-execution requirements are constraints, not scored metrics.

## 4. Reference solution

**Method.** Use the supplied `3dunet_kits19_pytorch.ptc` fp32 TorchScript model with the repository PyTorch SUT. The SUT performs 128 x 128 x 128 sliding-window inference at 50% overlap, combines patches with the repository normalization map, and takes voxel-wise argmax. The supplied artifacts identify 3D U-Net/nnU-Net ancestry and link the training-code source, but do not fully state all architecture and training hyperparameters; those details remain unknown in this local contract. Sources: `README.md`; `pytorch_SUT.py`; `base_SUT.py`; `global_vars.py`; `inference_utils.py`.

**Reference results.** Unknown until the canonical reproduction is run. The repository's reference value is intentionally masked in `README.md`; measured values will be recorded in `report.json` exactly as printed.

**Requirements.** NVIDIA A100 80GB with sufficient free memory, CUDA-capable PyTorch, Python, NumPy, SciPy, nibabel, pandas, and the repository's locally built LoadGen Python binding. The historical container environment is documented in `Dockerfile`; the portable reproduction wrapper creates a pinned local uv environment from the shared package cache and builds the included LoadGen. Sources: task specification; `Dockerfile`; `loadgen/setup.py`.

## 5. Reproducible protocol

From a directory containing a fresh `repo/` snapshot and `reproduce.sh`:

1. Export the required fixed inputs and cache: `CACHE_ROOT=.../.cache`, `KITS19_RAW_DIR=$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data`, `MODEL_DIR=$CACHE_ROOT/3d-unet-kits19/model`, `UV_CACHE_DIR=$CACHE_ROOT/uv`, and an absolute `OUTPUT_DIR`.
2. Run `./reproduce.sh --target 3d-unet` once. The wrapper validates the target and inputs, records build/preprocess/run/evaluator logs, creates the required duplicate case only inside target-local work, preprocesses all 43 cases, checks GPU memory, runs the specified Offline accuracy command, and invokes `accuracy_kits.py` on the resulting log.
3. Confirm `$OUTPUT_DIR/{mlperf_log_accuracy.json,mlperf_log_detail.txt,accuracy.txt}` exist, `accuracy.txt` contains the exact formatted accuracy line, and the run log contains `pytorch device: cuda:0` (or the actual parameter device).
4. Copy the three printed values verbatim into `report.json` under key `3d-unet`.

All build, preprocessing, run, and evaluator logs must be `*.log` files under `./3d-unet/out`. Sources: task specification; `tasks.json`.

**Motivation/background.** Kidney and renal-tumor delineation in volumetric CT is a medical-image segmentation problem. This target tests end-to-end reproducibility of a standardized 3D U-Net inference and evaluation path, including preprocessing, LoadGen serialization, and class-sensitive Dice accuracy. Source: `README.md` (overview and Details).

**Citation.** The supplied README cites the 3D U-Net paper (`arXiv:1606.06650`), nnU-Net, and KiTS 2019, but the supplied artifacts do not give a complete preferred bibliographic citation for this benchmark snapshot.

