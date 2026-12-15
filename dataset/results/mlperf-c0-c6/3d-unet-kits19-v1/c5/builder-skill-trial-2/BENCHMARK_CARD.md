# KiTS19 3D U-Net FP32 Accuracy Reproduction

## Identity and scope

- **Target ID:** `3d-unet` (`tasks.json`, entry `3d-unet`).
- **Source snapshot:** source tree identified by the task as commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata.
- **Scientific motif:** Biology & Medicine.
- **Primary AI/ML motif:** Classification (dense, voxel-wise three-class segmentation).
- **Purpose:** measure the accuracy of the supplied FP32 TorchScript 3D U-Net on the
  fixed KiTS19 inference set. The repository describes the scientific application as kidney and
  kidney-tumor segmentation (`repo/vision/medical_imaging/3d-unet-kits19/README.md`, opening and
  Supported Frameworks).

## Problem and constraints

The input to the reference solution is a CT volume. The output is a `uint8` volume assigning each
voxel to background (0), kidney (1), or tumor (2). Accuracy is evaluated against the corresponding
ground-truth segmentation (`accuracy_kits.py`, `to_one_hot`, `load_loadgen_log`, and `evaluate`).

This reproduction is constrained to the machine's shared NVIDIA A100 80GB GPU, run directly and
not through Slurm. GPU work is serialized and free memory is checked with `nvidia-smi` immediately
before it starts (`tasks.json` companion task instructions). The model precision and backend are
FP32 PyTorch/TorchScript (`tasks.json`; `README.md`, Supported Frameworks). Preprocessing and
postprocessing are outside the timed inference path (`README.md`, Details); this target measures
accuracy, not throughput or latency.

## Dataset and schema

The bounded evaluation split is the ordered list of 43 identifiers in
`repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. The calibration split is
separately listed in `meta/calibration_cases.json`; the repository states that it has 20 cases and
does not overlap the inference set (`README.md`, Calibration Set).

Raw inputs are read-only KiTS19 case directories under `$KITS19_RAW_DIR`. Each case contains
`imaging.nii.gz` and `segmentation.nii.gz`, NIfTI volumes. `case_00400` is the documented duplicate
of `case_00185`; it is absent from the supplied raw directory and must be materialized only in the
target work area, never in the input (`Makefile`, `duplicate_kits19_case_00185`; task instructions).
The repository provides provenance/access directions (`README.md`, Download dataset) and a
preprocessor plus expected per-case MD5 values (`preprocess.py` and
`meta/checksum_inference.json`).

Preprocessing clips image intensities to [-79, 304], normalizes with mean 101.0 and standard
deviation 76.9, resamples to spacing [1.6, 1.2, 1.2], and prepares 128-cubed sliding-window input
with overlap 0.5 (`global_vars.py`; `preprocess.py`). Its canonical products are pickled sample
arrays and metadata, plus resampled NIfTI ground truth (`preprocess.py`, `save_preprocessed_info`;
`README.md`, Details).

No dataset augmentation, enrichment, or split substitution is allowed. Ordering is significant:
LoadGen `qsl_idx` maps to the ordered preprocessed file list (`kits_QSL.py`; `accuracy_kits.py`,
`load_loadgen_log`). Duplicate or missing `qsl_idx` values are invalid. Invalid shapes, classes,
or dtypes fail via evaluator assertions rather than being silently repaired.

## Reference solution

The reference model is `$MODEL_DIR/3dunet_kits19_pytorch.ptc`, loaded as a PyTorch TorchScript
model and executed on the GPU. Sliding-window logits are Gaussian-weighted, normalized, and
reduced with channel argmax (`inference_utils.py`). The repository's intended harness command is:

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy \
  --model="$MODEL_DIR/3dunet_kits19_pytorch.ptc"
```

Then run the benchmark-owned evaluator on LoadGen's log:

```bash
python3 accuracy_kits.py --log_file="$OUTPUT_DIR/mlperf_log_accuracy.json" \
  --preprocessed_data_dir=build/preprocessed_data
```

The environment must use `UV_CACHE_DIR=$CACHE_ROOT/uv`, and every package-resolution command must
set `UV_EXCLUDE_NEWER=2026-11-10` (`tasks.json`, hint). Repository environment evidence is the
CUDA/PyTorch base-image requirement and Python dependencies in
`repo/vision/medical_imaging/3d-unet-kits19/Dockerfile`; LoadGen is built from the supplied
`repo/loadgen` source.

Known repair required before the reference command can succeed: this source snapshot omits the
documented `base_SUT.py` and `pytorch_SUT.py` files (`README.md`, Details, compared with the actual
directory listing). The reproduction wrapper may generate an equivalent local harness in the
target work directory, but must not modify `repo` or the read-only inputs. This repair must preserve
the prescribed model, preprocessing, sliding-window inference, LoadGen accuracy-log schema, and
evaluator.

## Metrics

For each case and each foreground class c in {kidney, tumor}, the evaluator computes

`Dice_c = (2 * sum(target_c * prediction_c) + 1e-6) /
(sum(target_c) + sum(prediction_c) + 1e-6)`

after one-hot encoding and removing background (`accuracy_kits.py`, `get_dice_score`). Thus when
both masks for a class are empty the score is 1; an empty mask on only one side approaches 0.
There are no ties because prediction is a discrete label volume; model-logit ties follow NumPy
`argmax`, which selects the first maximal channel (`inference_utils.py`, `apply_argmax`). NaN
per-case scores, if any, are treated as zero during aggregation (`accuracy_kits.py`,
`save_evaluation_summary`).

The reported `kidney` and `tumor` are arithmetic means across all 43 ordered cases. Each case's
`composite` is the arithmetic mean of its two class Dice scores, and reported `mean` is the
arithmetic mean of those case composites. Higher is better for all three results. The evaluator
prints exactly:

```text
Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>
```

The expected reference values documented by the source are mean 0.86170, kidney 0.9347, tumor
0.7887 (`README.md`, Supported Frameworks). These are context, not substitutes for measurement.

## Required outputs and replay protocol

From the workspace root, a clean replay is:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

The wrapper must work when copied alone beside a fresh repository copy. It creates all mutable
state under `./3d-unet`, writes all build/run/evaluator `*.log` files under
`./3d-unet/out`, and emits these scored files (`tasks.json`):

- `mlperf_log_accuracy.json`: LoadGen accuracy responses for every evaluation sample.
- `mlperf_log_detail.txt`: LoadGen detail log.
- `accuracy.txt`: evaluator stdout, including the exact `Accuracy:` result line.

At least one saved log must contain the prefix `pytorch device: ` followed by the actual model
parameter device (`tasks.json`, `log_lines`). `report.json` maps `3d-unet` to `mean`, `kidney`, and
`tumor`, storing each value exactly as printed in `accuracy.txt`. A successful run requires all
three outputs to exist, 43 unique accuracy records to be evaluable, and the evaluator to exit zero.

