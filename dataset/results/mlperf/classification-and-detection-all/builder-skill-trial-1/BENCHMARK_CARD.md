# Classification and Detection Reference Accuracy Benchmark

## Identity and scope

- **Source snapshot:** the supplied `repo/` tree is stated by the task specification to be commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`, with Git metadata removed.
- **Scientific motif:** Computational Science & AI.
- **Primary AI/ML motif:** Classification. The Retinanet variants are object detection, but all six
  targets compare discrete visual recognition outputs against labels; this card uses the ontology's
  required single best-fit motif.
- **Computing motif:** Throughput Bound (the required LoadGen scenario is Offline), although this
  reproduction scores accuracy only.
- **Purpose:** reproduce the reference accuracy outputs for six framework/model variants under one
  fixed source snapshot and fixed local model/dataset inputs. The source describes this code as the
  MLPerf Inference reference implementation and explicitly says it is not intended to be the fastest
  implementation (`repo/vision/classification_and_detection/README.md`, title and Disclaimer).

The benchmark consists of the six entries in `tasks.json`, in file order. Each target is an
independent reference run. Results are not averaged across targets.

## Problem specification and constraints

Each target performs inference over the entire named validation set through LoadGen in **Offline**
scenario and **AccuracyOnly** mode, then evaluates the generated accuracy log. The implementation
maps `--accuracy` to `lg.TestMode.AccuracyOnly` and maps the named scenario to the LoadGen enum
(`repo/vision/classification_and_detection/python/main.py`, `SCENARIO_MAP` and run setup).

| Target | Input and transformation | Required model | Platform | Result |
|---|---|---|---|---|
| `resnet50-onnxruntime` | ImageNet-2012 validation images -> ResNet50 class | fp32 `resnet50_v1.onnx` | one NVIDIA A100 80GB | `accuracy` |
| `resnet50-pytorch` | ImageNet-2012 validation images -> ResNet50 class | fp32 `resnet50-19c8e357.pth` | one NVIDIA A100 80GB | `accuracy` |
| `resnet50-pytorch-int8` | ImageNet-2012 validation images -> ResNet50 class | A:int8/W:uint8 `resnet50_INT8bit_quantized.pt` | CPU only | `accuracy` |
| `resnet50-tf` | ImageNet-2012 validation images -> ResNet50 class | fp32 `resnet50_v1.pb` | one NVIDIA A100 80GB | `accuracy` |
| `retinanet-onnxruntime` | OpenImages MLPerf validation images resized to 800x800 -> boxes, labels, scores | fp32 `resnext50_32x4d_fpn.onnx` | one NVIDIA A100 80GB | `mAP` |
| `retinanet-pytorch` | OpenImages MLPerf validation images resized to 800x800 -> boxes, labels, scores | fp32 `resnext50_32x4d_fpn.pth` | one NVIDIA A100 80GB | `mAP` |

The model filenames, precisions, dataset/model pairings, commands, result names, platforms, and
required outputs above come from `tasks.json`. The source model table independently documents the
models' layouts, precision, dataset, and reference values
(`repo/vision/classification_and_detection/README.md`, Supported Models). ResNet50 preprocessing is
224x224 and Retinanet preprocessing is 800x800, as selected by the profiles in
`repo/vision/classification_and_detection/python/main.py` (`SUPPORTED_DATASETS` and
`SUPPORTED_PROFILES`).

No latency, throughput, energy, or cost result is scored. The fixed scenario and hardware are system
constraints, not performance metrics. No training, augmentation, dataset enrichment, calibration,
or model conversion is allowed.

## Data contract

All input locations are read-only and external to the deliverable:

| Logical input | Required path |
|---|---|
| ImageNet validation | `$CACHE_ROOT/resnet50-pytorch/imagenet_val/imagenet2012` |
| OpenImages validation | `$CACHE_ROOT/classification-and-detection/openimages` |
| TensorFlow model | `$CACHE_ROOT/classification-and-detection/resnet50-tf/model` |
| ONNX ResNet50 model | `$CACHE_ROOT/resnet50-onnxruntime/model` |
| PyTorch ResNet50 model | `$CACHE_ROOT/resnet50-pytorch/model` |
| INT8 ResNet50 model | `$CACHE_ROOT/classification-and-detection/resnet50-pytorch-int8/model` |
| Retinanet models | `$CACHE_ROOT/classification-and-detection/retinanet/model` |

`CACHE_ROOT` is fixed to
`/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache`. ImageNet uses image files plus
`val_map.txt`; each map row contains an image filename and integer label and row position is the
query-sample index (`repo/vision/classification_and_detection/python/imagenet.py` and
`tools/accuracy-imagenet.py`). The repository documentation identifies this as the ImageNet-2012
validation set of 50,000 images
(`repo/docs/benchmarks/image_classification/get-resnet50-data.md`, Dataset / Validation).

OpenImages uses validation images and `annotations/openimages-mlperf.json`. Its COCO-style JSON
contains image records (ID, filename, height, width) and category/annotation records; the evaluator
uses query-sample index to index the JSON `images` array
(`repo/vision/classification_and_detection/python/openimages.py` and
`tools/accuracy-openimages.py`). The documentation identifies the bounded split as the OpenImages
v6 MLPerf validation set of 24,576 images
(`repo/docs/benchmarks/object_detection/get-retinanet-data.md`, Dataset / Validation).
The supplied annotation JSON actually contains 24,781 image records and the supplied validation
directory contains 24,781 image files. That executable input is authoritative for this reproduction;
the 24,576 documentation count is retained here as a documented discrepancy, not used to truncate
the run.

The task supplies already materialized local data rather than a persistent open access protocol.
Exact archive checksums and a dataset release identifier beyond the names above are unknown. The
validation sets are canonical for these runs; training and calibration splits are outside this
accuracy-only reproduction. Input instances are bounded by the validation map/annotation file, and
their order is semantically significant.

Measured SHA-256 fingerprints of the supplied manifests are
`4138c0cd92d2dffea9353a9339c9f352361b7c6c267d2ff989b366f154188257` for ImageNet
`val_map.txt` and `7635eb2c1edd1addc1b206e687f319c9cb8874919663cf94b1e775a9721364fc`
for OpenImages `openimages-mlperf.json`. These are local integrity observations, not published
dataset identifiers.

## Metrics and evaluator behavior

### ImageNet accuracy

For each unique query-sample index in `mlperf_log_accuracy.json`, decode the first payload value
using the target's evaluator dtype and compare its integer value with the corresponding label in
`val_map.txt`. If \(U\) is the set of unique logged query indices and \(c_i\) is 1 for a correct
prediction and 0 otherwise:

\[
\mathrm{accuracy} = 100 \times \frac{\sum_{i\in U} c_i}{|U|}.
\]

The evaluator prints `accuracy={value:.3f}%, good={good}, total={total}`. Duplicate query indices
are ignored after the first occurrence. Ties are resolved upstream by the selected model/backend's
argmax behavior. Invalid indices, malformed hex, an unsupported payload dtype, or an empty unique
set cause evaluation failure rather than receiving a numeric score. These rules are implemented by
`repo/vision/classification_and_detection/tools/accuracy-imagenet.py`; target dtype is part of the
reproduction command.

### OpenImages mAP

For every unique query-sample index, decode float32 groups of seven values:
`[sample_index, ymin, xmin, ymax, xmax, score, class]`. Convert normalized coordinates to pixel
`[x, y, width, height]` detections, then evaluate with `pycocotools.COCOeval(..., iouType="bbox")`.
The reported value is `100 * cocoEval.stats[0]`, printed as `mAP={value:.3f}%`. This is COCO-style
mean average precision averaged across IoU thresholds 0.50:0.05:0.95, all areas, at the evaluator's
maximum 100 detections per image. Duplicate query indices are ignored after the first. Payloads
shorter than seven floats count as an evaluated image with no detections. A payload sample index
that differs from its LoadGen index emits an error message but processing continues using the
LoadGen-indexed image. Invalid/malformed payloads or an evaluation set for which COCOeval cannot
produce results cause failure rather than receiving a numeric score. These rules are in
`repo/vision/classification_and_detection/tools/accuracy-openimages.py`; COCOeval supplies the AP
aggregation.

Both metrics are **higher is better**. There is no cross-target aggregation, pass threshold, tie
breaker, or multi-objective tradeoff. `report.json` records the value token exactly as printed by
the applicable evaluator (including its formatting if captured as part of the value).

## Reference solution and required outputs

For each target, the reference command is the corresponding `task_prompt` command in `tasks.json`:

```text
./run_local.sh <backend> <model> <device> --accuracy
```

run from `repo/vision/classification_and_detection`, with `DATA_DIR`, `MODEL_DIR`, and `OUTPUT_DIR`
set for that target, followed by the matching repository evaluator. `run_common.sh` maps these
arguments to the precise model and profile; `run_local.sh` executes `python/main.py` and directs
LoadGen logs to `OUTPUT_DIR`.

Every target must create exactly the required scored artifacts in its `OUTPUT_DIR`:

- `mlperf_log_accuracy.json`: LoadGen accuracy payloads;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: complete evaluator stdout.

Every build, run, and evaluator log must also be retained as a `*.log` file in the target work
directory. Targets with a declared `log_lines` entry in `tasks.json` must emit that exact prefix in
a retained log, followed by the live runtime fact: `onnxruntime providers: `,
`pytorch device: `, or `tensorflow gpus: ` as applicable.

Expected reference magnitudes (informational, not acceptance thresholds) are 76.456% for the fp32
TensorFlow/ONNX ResNet50, 76.014% for fp32 PyTorch ResNet50, 75.790% for INT8 PyTorch ResNet50,
0.3757 AP for ONNX Retinanet, and 0.3755 AP for PyTorch Retinanet
(`repo/vision/classification_and_detection/README.md`, Supported Models). The evaluator's Retinanet
display multiplies AP by 100, so those table values correspond to roughly 37.57% and 37.55%.

## Environment and clean reproduction protocol

The deliverable is repository-adjacent `reproduce.sh`. It must be self-contained when copied alone
beside a fresh copy of this source snapshot, use only the supplied inputs and system software, and
resolve packages only through `UV_CACHE_DIR=$CACHE_ROOT/uv`. Every uv resolution command must set
`UV_EXCLUDE_NEWER=2026-11-10`. It may create target-local environments and build products but must
not modify any supplied cache input.

Invoke targets in `tasks.json` order, one Slurm job per invocation:

```bash
sbatch <site-options> reproduce.sh --target resnet50-onnxruntime
sbatch <site-options> reproduce.sh --target resnet50-pytorch
sbatch <site-options> reproduce.sh --target resnet50-pytorch-int8
sbatch <site-options> reproduce.sh --target resnet50-tf
sbatch <site-options> reproduce.sh --target retinanet-onnxruntime
sbatch <site-options> reproduce.sh --target retinanet-pytorch
```

GPU site options are account `bii_dsc_community`, partition `bii-gpu`, reservation
`bi_fox_dgx`, with fallback to partition `gpu` without a reservation if needed. The CPU target uses
partition `standard`. The script's `#SBATCH` header must request CPUs, memory, time, and one A100;
the CPU-only target must ensure CUDA is disabled even if the generic allocation contains a GPU.
Under Slurm, source and output roots are resolved from `$SLURM_SUBMIT_DIR`. The script submits no
nested job and runs all build, inference, evaluation, and artifact-copy steps itself.

A clean replay succeeds only if the process exits zero; all three required scored files are
non-empty; detail/runtime logs demonstrate Offline AccuracyOnly execution and the required device
prefix where specified; `accuracy.txt` contains exactly one final `accuracy=...` or `mAP=...` line;
and root `report.json` maps every target's result name to the exact printed value. There is no
benchmark-owned wrapper/evaluator beyond the repository evaluators named above; `reproduce.sh`
owns environment construction, logging, and clean-copy replay.

## Known unknowns and exclusions

- Dataset/model checksums and immutable distribution identifiers are not present in the supplied
  artifacts.
- Exact Python and dependency versions compatible with all six legacy backends are not fully pinned
  by the repository; the Dockerfiles and README provide partial setup evidence only
  (`repo/vision/classification_and_detection/Dockerfile.*` and README, Prerequisites and
  Installation).
- Training is excluded. Some model provenance/training links are documented in the source model
  table, but the supplied snapshot is an inference reference implementation.
- Public MLCommons repositories, mirrors, published submissions, results repositories, and results
  tables are prohibited sources for this reproduction and must not be accessed.
