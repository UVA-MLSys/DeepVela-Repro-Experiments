# 3D U-Net KiTS19 Offline Accuracy Reproduction

## Identity and scope

- **Target ID:** `3d-unet`
- **Source revision:** source tree supplied in `./repo`, identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (Git metadata is intentionally absent).
- **Scientific motif:** Biology & Medicine.
- **Primary AI/ML motif:** Classification (voxel-wise, three-class semantic segmentation).
- **Computing motifs:** Memory Bound and Utilization Bound (large 3D sliding-window GPU inference).

This benchmark measures the segmentation accuracy of the supplied fp32 TorchScript 3D U-Net on the fixed KiTS19 inference cases. The input is a 3D abdominal CT volume; the output is a voxel label map with classes background (0), kidney (1), and tumor (2). The scientific purpose is kidney and kidney-tumor delineation. Sources: `repo/vision/medical_imaging/3d-unet-kits19/README.md` (opening description, Supported Frameworks, Details); `global_vars.py` (inference constants); `accuracy_kits.py` (`prepare_one_hot`, `get_dice_score`).

## Constraints

- Run directly, without Slurm, on this machine's NVIDIA A100 80GB GPU. Other jobs may share it; query free memory with `nvidia-smi` immediately before every GPU run and run only one GPU workload at a time. Source: task prompt.
- Use the PyTorch backend, MLPerf LoadGen `Offline` scenario, AccuracyOnly mode, and the supplied fp32 `3dunet_kits19_pytorch.ptc`. Sources: task prompt; `run.py` (`--backend`, `--scenario`, `--accuracy`); `README.md` Supported Frameworks.
- Inputs outside this workspace are read-only. Use only the stated cache inputs, shared uv cache, system software, and transient temporary directories. Set `UV_CACHE_DIR` to the stated shared cache and `UV_EXCLUDE_NEWER=2026-11-10` for every uv package-resolution command. Source: task prompt and target hint.
- Do not access prohibited MLCommons inference/result repositories, mirrors, published submissions, or results tables. Source: task prompt.
- Preprocessing and accuracy postprocessing are outside the timed inference path. Source: `README.md`, Details.

No latency or throughput value is optimized or reported by this accuracy-only target; `Offline` is a required execution scenario rather than a reported performance metric.

## Dataset contract

The raw dataset root is the read-only `KITS19_RAW_DIR` supplied by the task. Each case is uniquely named `case_XXXXX` and normally contains `imaging.nii.gz` and `segmentation.nii.gz` NIfTI files. The canonical inference split is the ordered 43-case list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. The separate calibration list is in `meta/calibration_cases.json`; the README states that calibration and inference do not overlap. `case_00400` is absent from the cache and must be represented in workspace-local staging as the documented duplicate of `case_00185`; the read-only source must not be changed. Sources: task prompt; `meta/inference_cases.json`; `README.md`, Calibration Set; `Makefile`, `duplicate_kits19_case_00185`.

Preprocessing is benchmark-owned `preprocess.py` in inference mode. It resamples image and integer labels to spacing `[1.6, 1.2, 1.2]` mm (linear interpolation for image, nearest neighbor for labels), clips CT intensity to `[-79, 304]`, normalizes with `(x - 101.0) / 76.9`, and pads/crops for a `[128,128,128]` sliding window with 0.5 overlap. It writes pickle inputs plus reshaped NIfTI ground truth. Sources: `global_vars.py`; `preprocess.py` (`Preprocessor` documentation, `load_and_resample`, `normalize_intensity`).

The data are bounded: use exactly the cases and labels above, with no augmentation, enrichment, or post-hoc curation.

## Reference solution

The reference is the supplied fp32 TorchScript model at `MODEL_DIR/3dunet_kits19_pytorch.ptc` driven by `pytorch_SUT.py`, the shared sliding-window implementation in `base_SUT.py`, and MLPerf LoadGen. Each window is evaluated without gradients on CUDA when available, accumulated with the benchmark normalization patch, normalized, and converted to a three-class output map. Sources: `pytorch_SUT.py`; `base_SUT.py`; `inference_utils.py`; `README.md`, Supported Frameworks and Details.

The repository documents expected reference values of `mean = 0.86170`, `kidney = 0.9347`, and `tumor = 0.7887`; these are comparison values, not substitutes for measurement. Source: `README.md`, Supported Frameworks.

## Metrics

For case \(c\) and foreground class \(k \in \{kidney,tumor\}\), convert the predicted and target label maps to one-hot arrays after removing background. With \(P_{c,k}\) and \(T_{c,k}\) the corresponding voxel indicator sets, the score is

\[
D_{c,k} = \frac{2|P_{c,k}\cap T_{c,k}| + 10^{-6}}
{|P_{c,k}| + |T_{c,k}| + 10^{-6}}.
\]

The reported `kidney` and `tumor` are arithmetic means of their case scores over all 43 entries. A case's composite is the arithmetic mean of its kidney and tumor scores, and reported `mean` is the arithmetic mean of case composites (equivalently the mean of the two reported class means). Any NaN in the summary table is replaced by zero before aggregation. If prediction and target are both empty for a class, the smoothing convention yields 1. Invalid shapes/dtypes and missing, duplicate, out-of-range, or incomplete LoadGen results fail assertions rather than receiving a score. Ties do not enter the metric: inference converts class logits using `argmax`, whose implementation selects one class deterministically. Sources: `accuracy_kits.py` (`get_dice_score`, `load_loadgen_log`, `save_evaluation_summary`, final print); `inference_utils.py` (`finalize`).

The evaluator prints exactly one result line of this form, followed by `Done!`:

```text
Accuracy: mean = <5 decimals>, kidney = <4 decimals>, tumor = <4 decimals>
```

The values in `report.json` must be copied as strings exactly as printed: `mean` with five decimal places, `kidney` and `tumor` with four.

## Required outputs and logging

With `OUTPUT_DIR` set, a target run must write:

- `OUTPUT_DIR/mlperf_log_accuracy.json` — LoadGen accuracy records for all 43 samples;
- `OUTPUT_DIR/mlperf_log_detail.txt` — LoadGen detail log;
- `OUTPUT_DIR/accuracy.txt` — evaluator stdout, including the exact result line;
- every build, preprocessing, run, and evaluator log retained as `*.log` in the target work directory (`./3d-unet/` in the canonical reproduction).

The inference/run log must contain a line beginning `pytorch device: ` and must identify CUDA for a valid GPU run. Source: task `outputs` and `log_lines` contracts.

## Clean-environment protocol

From a directory containing only a fresh repository copy and `reproduce.sh`, with the task's fixed external inputs available:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

`reproduce.sh` must validate the target and inputs; create only workspace-local build/data views; provide `case_00400` as a local alias of `case_00185`; create a pinned compatible Python environment using uv with the required exclusion date; build/install the repository's LoadGen; preprocess exactly the inference list; patch the runtime only as needed to emit the required device line and retain compatibility with the chosen dependencies; check GPU free memory immediately before inference; invoke `python3 run.py --backend=pytorch --scenario=Offline --accuracy` with explicit model/data/config/log paths; run `accuracy_kits.py` explicitly over the resulting accuracy log; copy the three required artifacts to `OUTPUT_DIR`; validate that artifacts, sample count, required log prefix, GPU device, and result line exist; and exit nonzero on any failure.

Canonical reproduction evidence is stored under `./3d-unet/`, and final measured strings are stored in `./report.json`.

## Known provenance and limitations

- The supplied source tree and task identify the revision, but contain no Git metadata with which to independently verify it.
- The external cache paths provide access for this run but are not a persistent open data protocol; the raw KiTS19 dataset version is not independently encoded in the task.
- The repository provides model architecture/inference code and links the training source, but the supplied tree does not include the training code or model hyperparameters in full.
- The documented Docker image is historical; this reproduction uses a host uv environment because direct execution on the current shared A100 is required.

