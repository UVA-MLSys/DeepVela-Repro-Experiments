# KiTS19 3D U-Net Accuracy Reproduction Benchmark

## Scope and provenance

This card defines the single `3d-unet` target in `tasks.json` for the source snapshot identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`. The scientific motif is **Biology & Medicine**; the primary AI/ML motif is **Classification** (dense voxel classification/segmentation); the computing motif is **Memory Bound** because inference accumulates full 3D volumes and overlapping 128-cubed windows. The motif classification is descriptive; the authoritative task and values come from the cited repository files.

## 1. Problem and constraints

Run fp32 PyTorch/TorchScript 3D U-Net inference in MLPerf LoadGen `Offline` accuracy mode and segment each CT voxel into background (0), kidney (1), or tumor (2). Inputs are preprocessed KiTS19 CT volumes; outputs are uint8 segmentation volumes carried in LoadGen's accuracy JSON. Report mean Dice, kidney Dice, and tumor Dice exactly as the evaluator prints them. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (Supported Frameworks, Commands, Details); `run.py` (CLI and accuracy mode); `accuracy_kits.py` (`to_one_hot`, `get_dice_score`, final print).

Required system/runtime constraints are:

- execute directly on this machine's shared NVIDIA A100 80GB GPU, not through Slurm;
- inspect free GPU memory before each GPU run and run GPU work serially;
- use the supplied fp32 `MODEL_DIR/3dunet_kits19_pytorch.ptc`;
- use only the supplied read-only cache inputs, `UV_CACHE_DIR`, system software, and workspace-local files; do not access the prohibited MLCommons repositories/results sources;
- set `UV_EXCLUDE_NEWER=2026-11-10` for every uv package-resolution command;
- produce the three named files under `OUTPUT_DIR` and preserve all build, run, and evaluator logs as `*.log` files there.

Source: task prompt and `tasks.json`. The benchmark compares accuracy, not latency or throughput; `Offline` is the required LoadGen scenario but no performance target is scored.

## 2. Dataset and schema

The bounded evaluation set is the ordered 43-case list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each identifier has the form `case_NNNNN`. Raw input for a normal case is:

```text
KITS19_RAW_DIR/case_NNNNN/imaging.nii.gz       # CT image, NIfTI
KITS19_RAW_DIR/case_NNNNN/segmentation.nii.gz  # voxel labels, NIfTI
```

`case_00400` is the documented duplicate of `case_00185`; it is absent from the supplied raw directory and must be reproduced workspace-locally without changing the input. Source: task prompt; `meta/inference_cases.json`; `Makefile` target `duplicate_kits19_case_00185`.

The preprocessing contract is fixed by `global_vars.py` and `preprocess.py`: clip CT intensity to [-79, 304], normalize with mean 101.0 and standard deviation 76.9, resample to spacing `[1.6, 1.2, 1.2]`, pad/crop for a `[128,128,128]` ROI, and use 50% sliding-window overlap. Preprocessed samples and metadata are pickle files; reshaped images/labels are also emitted as NIfTI. Checksums are defined by `meta/checksum_inference.json`. Sources: `global_vars.py`; `preprocess.py` class `Preprocessor`; `README.md` Details.

The repository defines a calibration list in `meta/calibration_cases.json` and states that it is disjoint from the inference set, but this accuracy target uses only the inference list. Training data are not part of this reproduction. Source: `README.md` Calibration Set.

The user supplies dataset access as a fixed local cache rather than a persistent public protocol. The dataset version beyond the bounded case list/checksums is not stated in the task snapshot.

## 3. Metrics and evaluator

The benchmark-owned evaluator is `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`. For class `c` in `{kidney, tumor}` and case `i`, after one-hot conversion and removal of background, it computes:

```text
Dice(i,c) = (2 * sum(target(i,c) * prediction(i,c)) + 1e-6)
            / (sum(target(i,c)) + sum(prediction(i,c)) + 1e-6)
```

Thus two empty masks score 1, one empty mask scores approximately 0, invalid/mismatched shapes or unexpected dtypes assert, and NaNs are replaced by zero during aggregation. There are no ranking ties. Per-case composite is the arithmetic mean of kidney and tumor Dice. `kidney` and `tumor` are arithmetic means across all evaluated cases; `mean` is the arithmetic mean of the two class means. Higher is better. Sources: `accuracy_kits.py` functions `get_dice_score`, `save_evaluation_summary`, and `main`.

The exact stdout result line is:

```text
Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}
```

The repository documents the fp32 reference as `mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887`; these are reference expectations, not values to copy into the measured report. Source: `README.md` Supported Frameworks.

## 4. Reference solution and required outputs

The reference solution consists of `run.py`, `base_SUT.py`, `pytorch_SUT.py`, `kits_QSL.py`, `inference_utils.py`, `preprocess.py`, and `accuracy_kits.py`, using the supplied TorchScript model. The model is loaded on `cuda:0` when CUDA is available and placed in evaluation mode. Sliding-window logits are Gaussian-weighted, normalized, and reduced by argmax. Sources: `pytorch_SUT.py`; `base_SUT.py`; `inference_utils.py`; `README.md` Details.

Canonical repository command after setup/preprocessing:

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy \
  --model="$MODEL_DIR/3dunet_kits19_pytorch.ptc"
python3 accuracy_kits.py \
  --log_file="$OUTPUT_DIR/mlperf_log_accuracy.json" \
  --preprocessed_data_dir=<workspace-preprocessed-directory>
```

The reproduction wrapper may pass explicit paths and set `LOG_PATH`, but must preserve these backend/scenario/accuracy semantics. The run log must contain a line beginning `pytorch device: `; if the snapshot does not print it, the wrapper must record the loaded model parameter device without altering the scientific computation. Source: `tasks.json` `task_prompt` and `log_lines`.

Required files:

- `OUTPUT_DIR/mlperf_log_accuracy.json`: LoadGen accuracy log;
- `OUTPUT_DIR/mlperf_log_detail.txt`: LoadGen detail log;
- `OUTPUT_DIR/accuracy.txt`: evaluator stdout, including the exact result line;
- one or more `OUTPUT_DIR/*.log` files covering environment/build, preprocessing/run, and evaluator activity.

## 5. Clean reproduction protocol

`./reproduce.sh --target 3d-unet` is the only required entry point. It must be copyable by itself beside a fresh source snapshot, must build its environment from the shared uv cache, must not modify `repo`, raw data, or model inputs, must create `case_00400` workspace-locally, must preprocess all 43 cases, must check GPU free memory immediately before inference, and must run inference/evaluation once. `OUTPUT_DIR` is required and all persistent intermediates must remain below the current workspace/target directory. The wrapper must fail on missing inputs, unsupported targets, failed preprocessing, missing required logs, or failed evaluation.

After the canonical run, `report.json` has schema:

```json
{"3d-unet":{"mean":"<exact printed value>","kidney":"<exact printed value>","tumor":"<exact printed value>"}}
```

The values are strings copied exactly from `accuracy.txt`, preserving the evaluator's five/four/four decimal formatting. Sources: task prompt; `tasks.json`; `accuracy_kits.py` final formatting.

## Known contract limitations

The snapshot does not provide a persistent public data-access protocol, an explicit raw-dataset release identifier, a benchmark paper citation, or a complete modern host-native dependency lockfile. The supplied wrapper must therefore pin a compatible environment as part of this reproduction, but must not claim that this repairs the upstream documentation itself.
