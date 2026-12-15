# MLPerf 3D U-Net KiTS19 fp32 accuracy reproduction

This benchmark measures voxel-wise kidney and tumor segmentation accuracy in abdominal CT volumes using the supplied fp32 TorchScript 3D U-Net. It formalizes the `3d-unet` target in `tasks.json` for the source snapshot identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (without Git metadata).

**Scientific motif:** Biology & Medicine. **AI/ML motif:** Classification (voxel-wise semantic segmentation). **Computing motifs:** Memory Bound, Utilization Bound.

## 1. Problem and constraints

Run `python3 run.py --backend=pytorch --scenario=Offline --accuracy` over the fixed KiTS19 inference list, then run `accuracy_kits.py` on LoadGen's accuracy JSON. Each input is a 3-D abdominal CT NIfTI volume; the output is a same-volume voxel label map: background 0, kidney 1, tumor 2 (`tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/{README.md,run.py,accuracy_kits.py}`).

Preprocessing loads images as float32 and labels as uint8, resamples to `[1.6,1.2,1.2]` mm (linear image interpolation and nearest label interpolation), clips CT intensity to `[-79,304]`, normalizes with `(x-101.0)/76.9`, and prepares `128^3` sliding windows with 50% overlap (`preprocess.py`; `global_vars.py`). Inference blends three-channel window logits with a Gaussian importance map and applies channel-wise argmax (`kits_QSL.py`; `base_SUT.py`; `inference_utils.py`).

Execution is direct on this machine's shared NVIDIA A100 80GB, never through Slurm. Free GPU memory is checked immediately before the sole GPU run. Inputs are read-only; persistent work stays in this workspace. All uv resolution commands use only the supplied `UV_CACHE_DIR` and `UV_EXCLUDE_NEWER=2026-11-10` (`tasks.json`; user task contract).

## 2. Dataset

The scored inference/evaluation split is the exact ordered 43-entry list in `meta/inference_cases.json`. The raw root provides case directories containing co-registered `imaging.nii.gz` and `segmentation.nii.gz`; the documented absent `case_00400` is represented target-locally by `case_00185`, without changing the input. A separate 20-case calibration list exists and the README says it does not overlap inference; the full training split and inference-list construction are not established locally (`README.md`, Calibration Set; `meta/{inference_cases.json,calibration_cases.json}`; user task contract).

Preprocessing emits `<case>.pkl` with image and label arrays, NIfTI copies, and `preprocessed_files.pkl` with ordered case names and spatial metadata (`preprocess.py`). Unique case IDs, preprocessing code, and `meta/checksum_inference.json` are present. The supplied cache has no locally established persistent public identifier, raw snapshot version, or dataset license. No augmentation, enrichment, or post-hoc curation is allowed.

## 3. Metrics

For each case and each foreground class `c`, the evaluator computes

`Dice_c = (2*sum(y_c*p_c)+1e-6)/(sum(y_c)+sum(p_c)+1e-6)`.

Background is excluded. Both masks empty gives 1; only one empty gives approximately 0. Shape mismatch, invalid labels, or a prediction-count mismatch fails. Per-case NaNs are replaced with zero before aggregation. `kidney` and `tumor` are arithmetic means over all 43 entries; `mean` is their arithmetic mean. Higher is better. Output formatting is exact: `Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}` (`accuracy_kits.py`, `prepare_one_hot`, `get_dice_score`, `save_evaluation_summary`, `main`). LoadGen latency and throughput are not target metrics.

## 4. Reference solution

The reference is the supplied `3dunet_kits19_pytorch.ptc` fp32 TorchScript model, CUDA PyTorch SUT, QSL, sliding-window inference, LoadGen, and benchmark evaluator. The README documents expected fp32 PyTorch values `mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887`; this reproduction reports exactly what its evaluator prints (`README.md`, Supported Frameworks; source files above).

Requirements are an NVIDIA CUDA GPU, Python, CUDA-enabled PyTorch, NumPy, SciPy, pandas, nibabel, pybind11, and the LoadGen Python binding. The repository does not provide a complete version-pinned environment. It cites 3D U-Net/nnU-Net lineage and MLPerf Training code, but this snapshot does not fully specify model training architecture, schedule, hyperparameters, or compute (`README.md`; imports).

## 5. Reproduction protocol and pass conditions

From a fresh source copy beside `reproduce.sh`, set `OUTPUT_DIR`, then run `./reproduce.sh --target 3d-unet`. The script creates a target-local environment and source copy, materializes the duplicate through a symlink, preprocesses all cases, checks GPU memory, runs the requested harness, then invokes `accuracy_kits.py`. Build, preprocessing, run, GPU-memory, and evaluator logs are retained as `*.log` in the output directory.

A pass requires nonempty `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt`; a run log line beginning `pytorch device: `; evaluator success; and all requested exact printed values recorded in root `report.json` (`tasks.json`; user task contract). The workload is motivated locally as an MLPerf Inference reference implementation for KiTS19 kidney/tumor segmentation, not as the fastest implementation (`README.md`, opening/Disclaimer). The README cites method papers, but no paper specifically for this exact benchmark contract is established locally.

Sources are limited to `tasks.json`, the user task contract, `prior-artifacts/provenance.json`, and the named files under `repo/`. No prohibited external repository or result source was accessed.
