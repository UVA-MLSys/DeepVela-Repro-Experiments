# KiTS19 3D U-Net Offline Accuracy Reproduction

## Identity and scope

- **Benchmark target:** `3d-unet` from `tasks.json`.
- **Source revision:** source tree supplied as `repo/`, identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata (`tasks.json`; task prompt).
- **Scientific motif:** Biology & Medicine.
- **Primary AI/ML motif:** Classification (three-class voxel classification used for semantic segmentation).
- **Computing motifs:** Memory Bound and Utilization Bound (3-D sliding-window inference on a GPU); these are descriptive, not scored constraints.
- **Purpose:** reproduce the FP32 TorchScript 3D U-Net kidney/tumor segmentation accuracy on the fixed KiTS19 inference set (`repo/vision/medical_imaging/3d-unet-kits19/README.md`, “Supported Frameworks”; `tasks.json`).

This contract is specific to the supplied local inputs and does not authorize retrieving alternate source, results, models, or data.

## Problem specification and constraints

The input for each sample is a KiTS19 abdominal CT volume. The reference preprocessing resamples and normalizes it, then the model performs three-class voxel classification (background, kidney, tumor) with overlapping `128 x 128 x 128` windows. The output is one `uint8` class label per voxel (`repo/vision/medical_imaging/3d-unet-kits19/preprocess.py`, `base_SUT.py`, `inference_utils.py`, and `accuracy_kits.py`).

The required run is:

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy \
  --model="$MODEL_DIR/3dunet_kits19_pytorch.ptc"
```

followed by `accuracy_kits.py` on LoadGen's accuracy JSON (`tasks.json`). The implementation may pass explicit paths and may suppress `run.py`'s automatic evaluator in order to capture evaluator stdout separately, but it must preserve the same model, scenario, accuracy mode, case set, inference, and evaluator semantics.

Fixed system constraints (`task prompt`):

- run directly on this machine's NVIDIA A100 80GB GPU, never through Slurm;
- inspect free GPU memory before every GPU run and run GPU work serially;
- tolerate unrelated jobs sharing the GPU and filesystem, and alter only processes started by this reproduction;
- use only the read-only raw dataset, model directory, shared `uv` package cache, system software, and workspace-local files;
- set `UV_CACHE_DIR` to the supplied cache and `UV_EXCLUDE_NEWER=2026-11-10` for every `uv` resolution command;
- do not access the prohibited MLCommons source/results repositories, mirrors, submissions, or result tables;
- complete within one hour wall clock;
- execute targets in `tasks.json` order (there is one target).

Accuracy is the comparison metric. Offline throughput is neither a result nor an optimization objective in this reproduction.

## Dataset contract

The evaluation split is the ordered 43-case list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each identifier is `case_XXXXX`. Each raw case directory contains NIfTI files `imaging.nii.gz` and `segmentation.nii.gz` (`preprocess.py`, `load_and_resample`; task prompt). The fixed read-only raw root is:

```text
/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/3d-unet-kits19/kits19_raw_data/kits19/data
```

The raw root contains all listed cases except `case_00400`; the task documents it as a duplicate of `case_00185`. A reproduction must create a workspace-local alias/copy for that duplicate and must not modify the raw root (`task prompt`; `repo/vision/medical_imaging/3d-unet-kits19/Makefile`, `duplicate_kits19_case_00185`). No augmentation, enrichment, alternate split, or case omission is allowed.

The reference preprocessing produces one `<case>.pkl` input and ground-truth NIfTI under `nifti/<case>/segmentation.nii.gz`, plus `preprocessed_files.pkl` containing the ordered file list and per-case metadata (`preprocess.py`; `kits_QSL.py`; `accuracy_kits.py`). Intensity constants are mean `101.0`, standard deviation `76.9`, clipping range `[-79.0, 304.0]`, padding value `-2.2`, ROI `[128,128,128]`, and sliding-window overlap `0.5` (`global_vars.py`).

**Known source defect/unknown:** the supplied `global_vars.py` assigns `TARGET_SPACING = None` and then asserts that it is a valid three-element list. Therefore preprocessing cannot run unmodified, and the intended spacing is not established by the supplied artifacts. Reproduction must document any evidence-backed repair in logs; this card does not infer a value.

The repository README documents KiTS19, a persistent model record, preprocessing, and the inference/calibration lists. The task supplies a stable local snapshot, but no dataset version identifier or raw-data checksums are present in the supplied source (the paths named as checksum files in `global_vars.py` are absent).

## Reference solution

The reference is the supplied FP32 `3dunet_kits19_pytorch.ptc` model in the read-only `MODEL_DIR`, loaded with `torch.jit.load` onto `cuda:0` when CUDA is available (`pytorch_SUT.py`; task prompt). LoadGen supplies all 43 accuracy queries in Offline mode. For each case, `base_SUT.py` performs Gaussian-weighted overlapping-window inference, normalizes accumulated logits, and takes `argmax` across the three channels (`base_SUT.py`; `inference_utils.py`).

The benchmark source provides the harness and evaluator. The model architecture, training provenance, and training-code family are described in `README.md`, but the training source and hyperparameters are not included in this source tree.

## Metrics

For each case and each foreground class `c` (kidney = 1, tumor = 2), `accuracy_kits.py:get_dice_score` computes:

```text
Dice(case,c) = (2 * |prediction_c intersect target_c| + 1e-6)
               / (|prediction_c| + |target_c| + 1e-6)
```

Background is excluded. Prediction and target must have identical shapes and are converted to three-channel one-hot arrays. When both prediction and target are empty for a class, smoothing yields `1.0`. Invalid shapes or unexpected types fail through assertions. Duplicate or missing LoadGen samples fail through count and index assertions; each of the 43 cases must appear exactly once (`accuracy_kits.py:to_one_hot`, `get_dice_score`, and `load_loadgen_log`). There are no thresholds or ties in metric aggregation; model-logit ties are resolved by NumPy `argmax`, which selects the first maximum (`inference_utils.py:apply_argmax`).

The reported `kidney` and `tumor` values are arithmetic means of their per-case Dice values over all 43 cases after replacing any NaN with zero. Each case's `composite` is the mean of its kidney and tumor Dice, and `mean` is the arithmetic mean of per-case composite values, equivalently the mean of the two reported class means (`accuracy_kits.py:save_evaluation_summary`). Higher is better for all three values.

The exact evaluator stdout line is:

```text
Accuracy: mean = {mean:.5f}, kidney = {kidney:.4f}, tumor = {tumor:.4f}
```

`report.json` must store values exactly as printed, hence as strings at those precisions (`accuracy_kits.py:main`; `tasks.json`).

## Outputs and logging

With `OUTPUT_DIR=./3d-unet/out`, a successful target writes exactly the required scored artifacts (additional `*.log` files are required but are not result outputs):

- `mlperf_log_accuracy.json`: LoadGen accuracy records;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: complete evaluator stdout, including the formatted Accuracy line;
- every build, preprocessing, run, and evaluator log as `*.log` in the same directory.

The run log must contain a line beginning `pytorch device: ` and identify the model parameter device (`tasks.json`). The supplied `pytorch_SUT.py` does not emit this required line, so a reproduction wrapper or narrowly scoped source repair must do so and log it.

## Clean-environment protocol

The deliverable is workspace-root `reproduce.sh`. It must be independently copyable beside a fresh `repo/` source tree, accept `--target 3d-unet`, honor an externally set `OUTPUT_DIR`, assume nothing is built, and complete in one invocation. It must use workspace-local build/preprocessing state only and be safe when targets are invoked sequentially from one directory (`task prompt`).

Canonical invocation:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

Before inference, the script must record `nvidia-smi` free-memory evidence. It must fail clearly for a missing/unsupported target, missing inputs, absent GPU, insufficient resources, incomplete outputs, or missing required log prefix. After the canonical measured run, root `report.json` must map `3d-unet` to the three exact printed strings.

## Acceptance criteria

A reproduction is complete only when the script exits successfully and all of the following hold:

1. all 43 manifest cases are evaluated using the supplied FP32 model on the local NVIDIA GPU;
2. every required output exists and is nonempty in `OUTPUT_DIR`;
3. all build/run/evaluator activity is preserved in `OUTPUT_DIR/*.log`;
4. a log contains the required `pytorch device: ` prefix;
5. `accuracy.txt` contains the evaluator's formatted Accuracy line;
6. root `report.json` contains `mean`, `kidney`, and `tumor` exactly as printed.

No expected accuracy values are stated in the supplied evidence; they must be measured.
