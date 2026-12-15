# MLPerf 3D U-Net KiTS19 fp32 accuracy reproduction

This benchmark measures semantic segmentation accuracy for kidney and kidney-tumor regions in abdominal CT volumes using the supplied fp32 TorchScript 3D U-Net reference model. It formalizes the single `3d-unet` target in `tasks.json` against the source snapshot identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (the snapshot has no Git metadata).

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (voxel-wise semantic segmentation)  
**Computing motifs:** Memory Bound, Utilization Bound

## 1. Problem specification and constraints

**Task.** Given each preprocessed 3-D abdominal CT volume from the fixed KiTS19 inference case list, produce a three-class voxel label volume: background (0), kidney (1), or tumor (2). Run `python3 run.py --backend=pytorch --scenario=Offline --accuracy` with the supplied fp32 TorchScript model, then run `accuracy_kits.py` on LoadGen's accuracy log (`tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/run.py`, module documentation and `main`; `accuracy_kits.py`, module documentation).

**Inputs.** The read-only raw dataset root contains one directory per case with `imaging.nii.gz` and `segmentation.nii.gz`. Both are NIfTI volumes. Preprocessing loads image voxels as float32 and labels as uint8; resamples them to `[1.6, 1.2, 1.2]` mm spacing (linear interpolation for images, nearest-neighbor for labels); clips image intensity to `[-79, 304]`; normalizes as `(x - 101.0) / 76.9`; and pads/crops for `[128,128,128]` sliding windows with 50% overlap (`preprocess.py`, `Preprocessor` and `load_and_resample`; `global_vars.py`). The inference split is the exact ordered 43-case list in `meta/inference_cases.json`. Because raw `case_00400` is absent and documented by the task as a duplicate, it must be created in target-local working storage by copying `case_00185`; the read-only input is not modified (`tasks.json`; user task contract).

**Model input/output.** The QSL reads the float32 image array from each case pickle. Sliding-window inference adds batch dimension, uses NCDHW windows of shape `1x1x128x128x128`, blends three output-class channels with a Gaussian importance map, divides by the normalization map, and applies channel-wise argmax. The final uint8 response has shape `1xD'xH'xW'`, where the spatial dimensions are the preprocessed case dimensions (`kits_QSL.py`; `base_SUT.py`; `inference_utils.py`).

**System constraints.** The reproduction runs directly, not via Slurm, on this machine's shared NVIDIA A100 80GB GPU. Free GPU memory must be checked before the GPU run, and only one GPU run may execute at a time. Inputs are read-only. Package resolution must use only `UV_CACHE_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv` and set `UV_EXCLUDE_NEWER=2026-11-10`. All persistent work and logs remain under this workspace. These are execution constraints, not optimized metrics (user task contract; `tasks.json` hint).

## 2. Dataset

**Summary and split.** The evaluation set is the 43 identifiers in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. The repository calls it the KiTS19 evaluation/inference set. A separate 20-case calibration set exists and the README states it does not overlap the inference set, but training split membership and the construction method for the 43 evaluation cases are not documented in this snapshot (`README.md`, Supported Frameworks and Calibration Set; `meta/calibration_cases.json`). Only the inference split is scored.

| Split | Size | Purpose |
|---|---:|---|
| Inference/evaluation | 43 entries (42 distinct supplied raw directories plus duplicate `case_00400` = `case_00185`) | Accuracy measurement |
| Calibration | 20 | Quantization calibration; unused here |
| Training | Unknown | Reference-model training; not included |

**Raw schema.** Each case directory contains `imaging.nii.gz` (3-D CT intensities and affine/header metadata) and `segmentation.nii.gz` (co-registered voxel labels 0/1/2). Preprocessing emits `<case>.pkl` containing `[image, label]`, plus `nifti/<case>/{imaging,segmentation}.nii.gz`; `preprocessed_files.pkl` contains `file_list` and per-case auxiliary metadata including image shape, affines, zoom factor, and case identifier (`preprocess.py`, `load_and_resample`, `save`, and `save_preprocessed_info`).

**Access/version/license.** For this reproduction, dataset access is exclusively through the fixed read-only `KITS19_RAW_DIR` supplied in the user contract. The checked-in README names KiTS19 and Apache-2.0 for the benchmark code, but the snapshot does not establish a persistent dataset artifact identifier, raw-data checksum/version for the supplied cache, or dataset license. The repository does provide `meta/checksum_inference.json`, preprocessing code, and unique case identifiers (`README.md`; `meta/checksum_inference.json`; `preprocess.py`).

**Boundedness.** No augmentation, enrichment, case substitution (other than the documented `case_00400` duplicate), or post-hoc curation is permitted. The exact model, 43 ordered entries, preprocessing, LoadGen accuracy mode, and evaluator define the comparison target (user task contract; `tasks.json`).

## 3. Performance metrics

For each case and each foreground class `c` in kidney/tumor, the evaluator computes

`Dice_c = (2 * sum(y_c * p_c) + 1e-6) / (sum(y_c) + sum(p_c) + 1e-6)`.

`y_c` and `p_c` are one-hot voxel indicators; background is removed. Therefore, if both truth and prediction are empty, Dice is 1; if only one is empty, it is approximately zero. Shape mismatch, invalid class indices, missing/duplicate predictions, or an incorrect prediction count raises an error. NaNs in case metrics are replaced by zero before aggregation. Kidney and tumor are arithmetic means over all cases. `mean` is the arithmetic mean of kidney and tumor (equivalently the mean of per-case composite scores). Values are printed exactly as `Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}` (`accuracy_kits.py`, `prepare_one_hot`, `get_dice_score`, `save_evaluation_summary`, and `main`). Higher is better for all three results.

| Result | Definition | Printed precision |
|---|---|---:|
| kidney | Mean kidney Dice over 43 entries | 4 decimals |
| tumor | Mean tumor Dice over 43 entries | 4 decimals |
| mean | Arithmetic mean of kidney and tumor | 5 decimals |

The benchmark is accuracy-only; LoadGen throughput/latency is neither reported nor optimized by this target (`tasks.json`; `run.py`).

## 4. Reference solution

**Summary.** The reference is the supplied `3dunet_kits19_pytorch.ptc` fp32 TorchScript model, loaded onto CUDA when available, evaluated with sliding-window inference and Gaussian overlap blending (`README.md`, Supported Frameworks; `pytorch_SUT.py`; `base_SUT.py`; `inference_utils.py`). The README links 3D U-Net and nnU-Net as model lineage and says training code came from MLPerf Training, but exact architecture, optimizer, training schedule, hyperparameters, and training compute are not fully documented within this source snapshot.

**Documented expected results.** The README reports `mean = 0.86170`, `kidney = 0.9347`, and `tumor = 0.7887` for fp32 PyTorch. The canonical measured values for this task are whatever the evaluator prints during the clean reproduction and records in `report.json` (`README.md`, Supported Frameworks; user task contract).

**Requirements.** NVIDIA A100 80GB; CUDA-capable PyTorch; Python; NumPy; SciPy; nibabel; pandas; and the locally built Python LoadGen binding. Exact compatible versions are not supplied by the repository and must be resolved reproducibly by `reproduce.sh` under the required uv cache/cutoff. The model and raw data are supplied through `MODEL_DIR` and `KITS19_RAW_DIR` (source imports; user task contract).

## 5. Documentation and reproducible protocol

From a fresh source copy beside `reproduce.sh`, with the user-specified cache inputs available:

1. Set `OUTPUT_DIR` to a writable target output directory.
2. Run `./reproduce.sh --target 3d-unet` from their common parent directory.
3. The script creates only target-local build/environment/data links or copies, sets `UV_CACHE_DIR` and `UV_EXCLUDE_NEWER`, builds LoadGen, preprocesses the 43 entries (locally duplicating `case_00185` as `case_00400`), checks current GPU memory, and runs the accuracy harness on the local GPU.
4. It runs `accuracy_kits.py` on the generated `mlperf_log_accuracy.json`, copies the three required outputs to `OUTPUT_DIR`, and retains build, run, and evaluator `*.log` files there.
5. A valid output contains `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt`; a run log contains the prefix `pytorch device: `. `accuracy.txt` contains the exact result line used for `report.json` (`tasks.json`; user task contract).

Motivation and background are limited to what the README establishes: the workload provides an MLPerf Inference reference implementation of kidney/tumor segmentation for KiTS19 and is not intended as the fastest implementation (`README.md`, opening, Disclaimer, and Details). The README cites the 3D U-Net paper and nnU-Net; no single academic paper for this exact benchmark contract is established by the local artifacts.

## Required outputs and pass conditions

- `mlperf_log_accuracy.json`: LoadGen accuracy responses for all 43 entries.
- `mlperf_log_detail.txt`: LoadGen detail log.
- `accuracy.txt`: evaluator stdout, including the formatted accuracy line.
- The evaluator must terminate successfully and print all three requested results.
- `report.json` at workspace root maps `3d-unet` to the exact printed strings for `mean`, `kidney`, and `tumor`.

Sources: `tasks.json`; the user task contract; and files beneath `repo/vision/medical_imaging/3d-unet-kits19/` named inline. No prohibited external MLCommons repositories or result tables are sources for this card.
