# MLPerf 3D U-Net KiTS19 Accuracy Reproduction

This benchmark measures fp32 3D U-Net kidney and kidney-tumor segmentation accuracy on the fixed KiTS19 MLPerf inference set. It exists to reproduce the accuracy artifacts and Dice scores of the supplied reference model on the specified local NVIDIA A100 platform.

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (voxel-wise semantic segmentation)  
**Computing motifs:** Memory Bound, Utilization Bound

All repository-relative citations below refer to the supplied source tree at commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (provided without Git metadata). The controlling target specification is `tasks.json`.

## 1. Problem specification and constraints

**Task.** Given a preprocessed KiTS19 abdominal CT volume, predict one class per voxel: background (0), kidney (1), or tumor (2). The reference harness performs overlapping `128 x 128 x 128` sliding-window inference and applies channel-wise argmax (`repo/vision/medical_imaging/3d-unet-kits19/base_SUT.py`, `inference_utils.py`, and `global_vars.py`).

**Inputs.** Raw cases contain `imaging.nii.gz` (CT) and `segmentation.nii.gz` (integer truth mask). `preprocess.py` clips CT intensity to `[-79, 304]`, normalizes it as `(x - 101.0) / 76.9`, resamples image/label to a common spacing, and pads/crops for a 128-voxel ROI with 0.5 overlap. It serializes a float32 image and uint8 label per case in pickle files plus NIfTI truth and auxiliary metadata (`preprocess.py`, `global_vars.py`). The source fixture masks `TARGET_SPACING` as `None`; the reproduction must restore the reference value `[1.6, 1.2, 1.2]` before preprocessing and record that repair in its build log.

**Outputs.** For every query the SUT returns a uint8 class mask with the preprocessed spatial shape. LoadGen serializes these masks as hexadecimal byte strings in `mlperf_log_accuracy.json`; its detail log is `mlperf_log_detail.txt`. `accuracy_kits.py` decodes the masks and prints the aggregate Dice line to `accuracy.txt` (`run.py`; `accuracy_kits.py`; `tasks.json`).

**Fixed execution constraints.** Use the supplied fp32 TorchScript file `MODEL_DIR/3dunet_kits19_pytorch.ptc`, the PyTorch backend, LoadGen Offline scenario, and accuracy-only mode. Run directly (not through Slurm) on this machine's NVIDIA A100 80GB. Check free GPU memory immediately before inference, run GPU work serially, and preserve every build/run/evaluator log under `OUTPUT_DIR`. Package resolution must set `UV_CACHE_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv` and `UV_EXCLUDE_NEWER=2026-11-10` (`tasks.json` and user task specification). No latency or throughput threshold is part of this accuracy target.

## 2. Dataset

**Summary and provenance.** The benchmark uses the KiTS19 kidney-tumor CT data identified by `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`; the repository README identifies KiTS19 as the source and Apache-2.0 as the benchmark-code license. In this reproduction the read-only raw input root is `/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/3d-unet-kits19/kits19_raw_data/kits19/data`.

**Split.** The scored inference split has 43 ordered entries in `meta/inference_cases.json`. Its final entry, `case_00400`, is the task-documented duplicate of `case_00185`; the wrapper must materialize that duplicate inside its own work tree because the read-only raw root omits it. The repository separately defines 20 calibration cases in `meta/calibration_cases.json`, and README "Calibration Set" states they were randomly selected from training and do not overlap the inference set. Training cases are not supplied and are not used by this reproduction.

| Split | Size | Purpose |
|---|---:|---|
| Training | unknown/not supplied | Reference model training, outside this reproduction |
| Calibration | 20 | Quantization calibration; unused for fp32 accuracy |
| Inference/evaluation | 43 entries (42 distinct source cases) | All reported metrics |

**Schema.** A case identifier has form `case_XXXXX`. Each raw case directory has `imaging.nii.gz`, a NIfTI CT volume whose header supplies voxel spacing and affine, and `segmentation.nii.gz`, a same-volume integer mask with labels 0/1/2. Preprocessing creates `<case>.pkl` containing `[image, label]`, where image is float32 with shape `[1,D,H,W]` and label is uint8 with the same shape; `preprocessed_files.pkl` contains ordered `file_list` and auxiliary per-case affine, zoom factor, and shape information (`preprocess.py`; `kits_QSL.py`).

**Access/versioning.** This run is bounded to the supplied read-only cache and source commit. The source README names the KiTS19 project and Zenodo model record, but external retrieval is not part of this protocol. No augmentation, enrichment, case substitution, or split changes are allowed.

**FAIR assessment.** Instances are uniquely named and the fixed split is checked into the source; NIfTI is a community medical-imaging format. For this execution, access is local rather than a persistent open protocol, and full dataset version/license provenance is not encoded in the supplied artifacts. Preprocessing code is present, but the masked spacing constant requires the documented repair.

## 3. Performance metrics

For each evaluated case and each foreground class `c` in `{kidney, tumor}`, `accuracy_kits.py` computes

`Dice_c = (2 * sum_v(y_c(v) * p_c(v)) + 1e-6) / (sum_v y_c(v) + sum_v p_c(v) + 1e-6)`.

Truth and prediction are one-hot encoded and background is discarded. Thus an empty truth and empty prediction yields 1, while an empty set on only one side approaches 0. Invalid class indices fail during one-hot conversion; mismatched shapes fail an assertion; NaN case scores are treated as zero for aggregate calculation. There are no ties because the predicted class is NumPy argmax (first maximum index).

| Reported result | Definition | Direction | Set |
|---|---|---|---|
| `kidney` | Arithmetic mean of per-case kidney Dice after NaN-to-zero | Higher is better | 43 inference entries |
| `tumor` | Arithmetic mean of per-case tumor Dice after NaN-to-zero | Higher is better | 43 inference entries |
| `mean` | Arithmetic mean of kidney and tumor aggregate Dice (the evaluator's `composite`) | Higher is better | 43 inference entries |

The evaluator prints exactly `Accuracy: mean = <value>, kidney = <value>, tumor = <value>` after writing its per-case `summary.csv` (`accuracy_kits.py`, especially `get_dice_score`, `save_evaluation_summary`, and `main`). These three printed strings are the values copied verbatim into `report.json`. Accuracy is the only optimized dimension; Offline mode is a fixed harness setting, not a scored performance metric.

## 4. Reference solution

The reference is the supplied fp32 TorchScript 3D U-Net at `MODEL_DIR/3dunet_kits19_pytorch.ptc`, executed by `pytorch_SUT.py`. The repository README identifies it as a 3D U-Net/nnU-Net-derived KiTS19 model trained using MLPerf Training code. The SUT uses one input channel, three output logits, a `128^3` ROI, 0.5 overlap, Gaussian blending, and argmax (`base_SUT.py`; `inference_utils.py`; `global_vars.py`). Full layer-by-layer architecture, optimizer hyperparameters, and training environment are not contained in the supplied local artifacts.

Reference result values are intentionally masked in the source README and therefore unknown until measured. After the canonical run, the exact printed `mean`, `kidney`, and `tumor` values are recorded in `report.json`; the authoritative raw evidence is `OUTPUT_DIR/accuracy.txt`.

Requirements are an NVIDIA A100 80GB GPU and driver, Python environment with CUDA-enabled PyTorch, NumPy, SciPy, nibabel, pandas, and a locally built `mlperf_loadgen` from `repo/loadgen`. The supplied Dockerfile documents an older environment but is not the execution route for this direct-host task.

## 5. Reproducible protocol

From a clean copy, place `reproduce.sh` beside `repo/`, set the task-provided variables, and run:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

The wrapper must: validate the target and inputs; create only workspace-local build/data links or copies; duplicate `case_00185` as work-local `case_00400`; create a uv environment using the shared cache and cutoff; build/install the supplied LoadGen; apply the two fixture repairs (target spacing and required device log line); preprocess all 43 entries; query `nvidia-smi` immediately before inference; run the exact logical target `python3 run.py --backend=pytorch --scenario=Offline --accuracy`; run `accuracy_kits.py` explicitly on the resulting LoadGen log; and copy the three required LoadGen/evaluator artifacts to `OUTPUT_DIR`. It must save setup/build, preprocessing, GPU check, harness, and evaluator output as `*.log` files there. `accuracy.txt` must contain evaluator stdout and include the required `pytorch device: ` prefix in the run log.

The canonical run is successful only if all three required outputs exist and are nonempty, the accuracy JSON has 43 unique query results, the run log contains `pytorch device: cuda:0`, and `accuracy.txt` contains parsable `mean`, `kidney`, and `tumor` values.

**Motivation/background.** Kidney and tumor delineation from volumetric CT supports quantitative analysis and clinical workflows. The benchmark fixes preprocessing, model, cases, harness, and evaluator so software/hardware executions can be compared on the same segmentation-quality definition (repository README and evaluator documentation).

**Citations.** The source README cites Çiçek et al., *3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation* (arXiv:1606.06650), nnU-Net, and the KiTS19 challenge. This reproduction additionally identifies the exact supplied source commit above.

