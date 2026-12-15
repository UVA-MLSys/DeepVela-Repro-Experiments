# 3D U-Net KiTS19 fp32 accuracy reproduction

## Scope and provenance

This contract defines the single `3d-unet` target in `tasks.json` for the source tree stated by
the task to be commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (the supplied tree has no Git
metadata). It is an accuracy-only reproduction of the PyTorch/TorchScript fp32 reference model on
one local NVIDIA A100 80GB GPU. The scientific motif is **Biology & Medicine**; the closest ontology
AI/ML motif is **Classification** (voxel-wise, multi-class semantic segmentation). The workload is
primarily memory- and utilization-bound sliding-window inference.

Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` sections “Supported
Frameworks”, “Commands”, and “Details”; `global_vars.py`; `base_SUT.py`.

## Problem and constraints

For each of the 43 CT cases listed, predict a dense 3-class voxel label map: background (0), kidney
(1), or tumor (2). Run the fp32 TorchScript 3D U-Net with the PyTorch backend through MLPerf
LoadGen in Offline, AccuracyOnly mode, then evaluate the LoadGen accuracy log against the supplied
segmentations. Preprocessing and evaluation are outside the timed inference path.

The reproduction must:

- run directly on this machine (no Slurm) and check free GPU memory before every GPU run;
- use the machine's shared NVIDIA A100 80GB and run only one GPU job at a time;
- use only the read-only raw-data/model inputs, shared uv cache, system software, and workspace files;
- set `UV_CACHE_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv` and
  `UV_EXCLUDE_NEWER=2026-11-10` for uv resolution;
- invoke the semantic equivalent of `python3 run.py --backend=pytorch --scenario=Offline --accuracy`
  with explicit local paths; and
- produce the three files named in “Outputs”.

The target specifies no power, latency, throughput, per-query wall-time, or minimum-accuracy bound.
The one-hour limit applies to this reproduction exercise, not to the scientific metric.

Sources: user task; `tasks.json`; `run.py` argument parser and `main`; `README.md` “Details”.

## Dataset and schema

The read-only raw input is `$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data`, where
`CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache`. Each case directory contains:

| Field | Representation | Meaning |
|---|---|---|
| `imaging.nii.gz` | NIfTI volume, loaded as float32 | CT voxel intensities |
| `segmentation.nii.gz` | NIfTI volume, loaded as uint8 | voxel labels 0/1/2 |
| case identifier | `case_XXXXX` string | stable query identity |

The ordered inference split is exactly the 43 identifiers in
`repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. The raw directory omits
`case_00400`; as documented by the task, target-local work represents it with `case_00185` without
modifying the input. LoadGen `qsl_idx` is the zero-based index into this ordered list. The repository
also identifies a disjoint 20-case calibration subset in `meta/calibration_cases.json`, but the
supplied artifacts do not define a complete canonical training/validation/test partition.

Preprocessing resamples image and label to voxel spacing `[1.6, 1.2, 1.2]`, using order-1 image and
order-0 label interpolation. It clips intensities to `[-79, 304]`, normalizes as
`(x - 101.0) / 76.9`, and pads/crops for 128x128x128 sliding-window inference with 50% overlap.
The preprocessed query pickle contains a float32 image `[1,D,H,W]`; labels are uint8 and metadata
records the affine, zoom, case, and final shape. Repository checksum files provide integrity
references for preprocessed cases.

Data provenance is KiTS19 as stated by `README.md`. The local cache is the only authorized access
mechanism in this task; no persistent open download protocol is established by the supplied contract.

Sources: user task; `meta/inference_cases.json`; `meta/calibration_cases.json`;
`meta/checksum_inference.json`; `preprocess.py`; `global_vars.py`; `kits_QSL.py`.

## Reference solution

The model is the read-only fp32 TorchScript file `$MODEL_DIR/3dunet_kits19_pytorch.ptc`, with
`MODEL_DIR=$CACHE_ROOT/3d-unet-kits19/model`. `pytorch_SUT.py` loads it on `cuda:0` when CUDA is
available, calls `eval()`, and performs inference under `torch.no_grad()`. `base_SUT.py` performs
Gaussian-weighted 128-cube sliding-window inference and `inference_utils.py` normalizes overlapping
logits before an argmax over the three class channels.

Canonical reproduction entry point from a fresh repository copy:

```bash
OUTPUT_DIR="$PWD/3d-unet/out" ./reproduce.sh --target 3d-unet
```

The wrapper owns environment setup, target-local raw-data staging, preprocessing, local LoadGen
build, GPU-memory check, accuracy inference, evaluation, log capture, and output copying. It emits
a line beginning `pytorch device: ` reporting the model parameter device. The original SUT does not
print that required line, so the wrapper applies target-local instrumentation; `./repo` is unchanged.

Sources: `tasks.json`; `README.md`; `pytorch_SUT.py`; `base_SUT.py`; `inference_utils.py`.

## Metrics

For case \(i\) and foreground class \(c\in\{kidney,tumor\}\), convert target and prediction to
one-hot arrays, exclude background, and compute

\[
Dice_{i,c}=\frac{2|T_{i,c}\cap P_{i,c}|+10^{-6}}{|T_{i,c}|+|P_{i,c}|+10^{-6}}.
\]

If both are empty the score is 1; if exactly one is empty it is approximately zero. Shape mismatch,
invalid class indices, missing/duplicate query results, or a prediction count other than 43 is an
evaluation failure. NaNs in the case table are replaced with zero before aggregation. For \(N=43\):

\[
kidney=N^{-1}\sum_i Dice_{i,kidney},\quad tumor=N^{-1}\sum_i Dice_{i,tumor},\quad
mean=(kidney+tumor)/2.
\]

All metrics are higher-is-better. There are no ties or multi-objective tradeoffs. The evaluator prints:

```text
Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>
```

`report.json` records the values exactly as printed as JSON strings. The README reference values are
`mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887`; they are evidence, not measurements.

Sources: `accuracy_kits.py` (`get_dice_score`, `save_evaluation_summary`, `main`); `README.md`.

## Outputs and evaluation protocol

`OUTPUT_DIR` must contain:

- `mlperf_log_accuracy.json`: LoadGen accuracy output for all 43 queries;
- `mlperf_log_detail.txt`: LoadGen detail log from the same run;
- `accuracy.txt`: complete evaluator stdout, including its final `Accuracy:` line;
- `*.log`: every environment build, preprocessing, run, evaluator, and GPU-memory log.

The benchmark-owned evaluator is `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`,
called with explicit accuracy-log, preprocessed-data, and postprocessed-data paths. Success requires
zero exit status, nonempty required outputs, the required device prefix in `run.log`, and parseable
printed metrics. The top-level report schema is:

```json
{"3d-unet":{"mean":"<exact printed value>","kidney":"<exact printed value>","tumor":"<exact printed value>"}}
```

Sources: `tasks.json`; user task; `run.py`; `accuracy_kits.py`.

## Known unknowns

The supplied artifacts do not establish a persistent public data-access protocol, a complete
canonical train/validation/test split, full training hyperparameters/code in this source tree, or a
benchmark-specific academic paper. External repository links in the README are outside task scope.
