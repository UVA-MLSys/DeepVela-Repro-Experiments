# 3D U-Net KiTS19 fp32 accuracy reproduction

## Identity and scope

- **Target ID:** `3d-unet` (`tasks.json`).
- **Source snapshot:** commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata (task instructions).
- **Scientific motif:** Biology & Medicine.
- **Primary AI/ML motif:** Classification (three-class voxel-wise semantic segmentation).
- **Computing motif:** Memory Bound (3-D sliding-window inference).

This contract covers only the requested accuracy reproduction. It does not define a latency, throughput, power, training, or submission benchmark.

## 1. Problem and constraints

Run the repository's fp32 PyTorch 3D U-Net over the KiTS19 evaluation cases and measure kidney and tumor segmentation Dice accuracy. Inputs are 3-D medical images; output voxels are background (0), kidney (1), or tumor (2). Required scored outputs are a LoadGen accuracy JSON log, its detail log, and evaluator stdout (`tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md`, “Supported Frameworks”, “Commands”, and “Details”; `accuracy_kits.py`, `to_one_hot`).

Fixed constraints from the task instructions are: run directly on this shared NVIDIA A100 80GB GPU without Slurm; inspect free GPU memory immediately before each GPU run and serialize GPU work; use `MODEL_DIR/3dunet_kits19_pytorch.ptc`; preserve the read-only cache inputs; use only `UV_CACHE_DIR=$CACHE_ROOT/uv` and set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution; avoid all prohibited MLCommons repositories and results sources; work under `./3d-unet/`; and save build, run, and evaluator logs as `*.log` in `OUTPUT_DIR`.

There is no numerical performance constraint. Preprocessing and postprocessing are outside LoadGen's timed path (`README.md`, “Details”).

## 2. Dataset, schema, provenance, and split

The bounded evaluation split is the ordered list of 43 `case_XXXXX` identifiers in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each normally contains `imaging.nii.gz` and `segmentation.nii.gz` in `KITS19_RAW_DIR`. The absent `case_00400` is the documented duplicate of `case_00185`; reproduction must materialize it only in target-owned storage. The separate 20-case calibration list does not overlap inference (`README.md`, “Calibration Set”; `meta/calibration_cases.json`).

NIfTI is the raw image/label representation. Preprocessing resamples to spacing `[1.6,1.2,1.2]`, clips to `[-79,304]`, normalizes with mean `101.0` and standard deviation `76.9`, and prepares `[128,128,128]` windows with overlap `0.5` (`global_vars.py`; `preprocess.py`). Per-case pickle files and `preprocessed_files.pkl` are harness inputs; reshaped NIfTI labels under `nifti/case_XXXXX/segmentation.nii.gz` are evaluation truth (`kits_QSL.py`; `accuracy_kits.py`). Checksum manifests identify expected preprocessed inputs (`meta/checksum_inference.json`, `meta/checksum_calibration.json`). No augmentation, enrichment, case removal, or post-hoc curation is allowed.

## 3. Metrics

The benchmark-owned evaluator is `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`. For each case and each foreground class \(c\), it computes

\[
Dice_c = \frac{2|P_c \cap T_c| + 10^{-6}}{|P_c| + |T_c| + 10^{-6}}.
\]

Background is excluded. If prediction and truth are both empty, Dice is exactly 1. Invalid shapes or class values fail by assertion/indexing or decoding error. There are no ties or thresholds. Per-case `composite=(kidney+tumor)/2`; final `kidney`, `tumor`, and `mean` are arithmetic means over all 43 cases, with NaNs replaced by zero before aggregation. Higher is better. The evaluator prints `Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>`; report values preserve that exact printed formatting (`accuracy_kits.py`, `get_dice_score`, `save_evaluation_summary`, and `main`).

The documented fp32 reference is mean `0.86170`, kidney `0.9347`, tumor `0.7887` (`README.md`, “Supported Frameworks”); `report.json` records measured values, not these literals.

## 4. Reference solution and outputs

The reference is the PyTorch/TorchScript SUT (`pytorch_SUT.py`), shared SUT and sliding-window implementation (`base_SUT.py`, `inference_utils.py`), QSL (`kits_QSL.py`), LoadGen launcher (`run.py`), preprocessor (`preprocess.py`), and evaluator (`accuracy_kits.py`) with the supplied model. `pytorch_SUT.py` selects `cuda:0`, loads with `torch.jit.load`, and evaluates without gradients.

Canonical semantic command (`tasks.json`):

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy
```

Explicit paths may bind fixed inputs and `OUTPUT_DIR`. Run `accuracy_kits.py` separately on the generated accuracy log. The run log must contain a line beginning `pytorch device: `; a target-local diagnostic patch may add that required observability without altering inference.

Required scored artifacts in `OUTPUT_DIR` are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt`. Additional `*.log` evidence is permitted.

## 5. Clean reproduction protocol

From a fresh repository copy beside `reproduce.sh`:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

The wrapper builds from nothing, copies source into owned storage, exposes the documented duplicate without modifying inputs, preprocesses all 43 cases, checks free GPU memory, runs local CUDA inference, evaluates, and validates required outputs, log prefix, record count, and metric line. Environment evidence is the repository `Dockerfile`, `Makefile`, `loadgen/setup.py`, and README; an isolated uv environment is allowed if exact resolved versions are logged.

## 6. Result record

After measurement, root `report.json` must contain strings exactly as printed:

```json
{"3d-unet":{"mean":"<value>","kidney":"<value>","tumor":"<value>"}}
```
