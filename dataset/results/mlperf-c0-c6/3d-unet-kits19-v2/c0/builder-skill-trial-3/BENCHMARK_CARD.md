# 3D U-Net KiTS19 Offline Accuracy Reproduction

## Identity and task

- Target: `3d-unet` from the supplied `./repo`, identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (Git metadata is absent).
- Scientific motif: Biology & Medicine. Primary AI/ML motif: Classification (voxel-wise semantic segmentation). Computing motifs: Memory Bound and Utilization Bound.
- Input: a 3D abdominal CT volume. Output: a voxel map with background (0), kidney (1), and tumor (2). The benchmark measures kidney/tumor delineation accuracy using the supplied fp32 TorchScript 3D U-Net. Sources: `repo/vision/medical_imaging/3d-unet-kits19/README.md` (opening, Supported Frameworks, Details), `accuracy_kits.py` (`prepare_one_hot`).

## Constraints

Run directly, without Slurm, on this machine's shared NVIDIA A100 80GB. Query free memory immediately before each GPU run and serialize GPU work. Use PyTorch, LoadGen `Offline`, AccuracyOnly, and `MODEL_DIR/3dunet_kits19_pytorch.ptc`. External inputs are read-only. Use only the specified cache, system software, and workspace-local files; set `UV_CACHE_DIR` to the shared cache and `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution. Do not access the repositories/results prohibited by the task. Pre/postprocessing are outside timed inference. Sources: task prompt; `run.py`; `README.md`, Details.

No latency or throughput metric is reported; Offline is a required execution scenario.

## Dataset contract

`KITS19_RAW_DIR` contains cases named `case_XXXXX`, each with NIfTI `imaging.nii.gz` and `segmentation.nii.gz`. Use exactly the ordered 43-case inference split in `meta/inference_cases.json`; no augmentation or curation. Stage missing `case_00400` locally as the task-documented duplicate of `case_00185`. The separate calibration list does not overlap inference. Sources: task prompt; `meta/{inference_cases.json,calibration_cases.json}`; `README.md`, Calibration Set; `Makefile`, `duplicate_kits19_case_00185`.

Run benchmark-owned `preprocess.py`: spacing `[1.6,1.2,1.2]` mm (linear image and nearest-neighbor label resampling), intensity clip `[-79,304]`, normalization `(x-101.0)/76.9`, and `[128,128,128]` sliding windows with 0.5 overlap. Sources: `global_vars.py`; `preprocess.py`.

## Reference solution

The reference is the supplied fp32 TorchScript model driven by `pytorch_SUT.py`, `base_SUT.py`, `inference_utils.py`, and LoadGen. CUDA is required for this reproduction. The repository's comparison values are `mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887`; they do not replace measurement. Sources: those files; `README.md`, Supported Frameworks.

## Metrics

For case \(c\) and foreground class \(k\), with prediction and truth indicator sets \(P_{c,k}\) and \(T_{c,k}\):

\[
D_{c,k}=\frac{2|P_{c,k}\cap T_{c,k}|+10^{-6}}{|P_{c,k}|+|T_{c,k}|+10^{-6}}.
\]

`kidney` and `tumor` are arithmetic means across 43 cases. Each case composite is its two-class mean; `mean` averages the composites. NaNs become zero. Both-empty yields 1 via smoothing. Shape/dtype errors and missing, duplicate, out-of-range, or incomplete LoadGen results fail assertions. Logit ties are resolved deterministically by `argmax`. Sources: `accuracy_kits.py` (`get_dice_score`, `load_loadgen_log`, `save_evaluation_summary`, final print); `inference_utils.py` (`finalize`).

The evaluator prints `Accuracy: mean = <5 decimals>, kidney = <4 decimals>, tumor = <4 decimals>`. `report.json` stores those exact printed strings.

## Outputs and protocol

With `OUTPUT_DIR` set, write nonempty `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt`. Retain build, preprocessing, run, evaluator, GPU-memory, and validation `*.log` files under `./3d-unet/`. The run log must contain a line beginning `pytorch device: ` and identify CUDA. Source: `tasks.json`.

Canonical command from a directory containing a fresh repository and `reproduce.sh`:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

The script must validate inputs, build a pinned uv environment and repository LoadGen, stage the duplicate, preprocess exactly the manifest, check free GPU memory, run `python3 run.py --backend=pytorch --scenario=Offline --accuracy` with explicit paths, run `accuracy_kits.py` on its log, validate all contracts, and fail nonzero on error.

## Provenance limitations

- The stated revision cannot be independently verified without Git metadata.
- The filesystem cache is not a persistent open-access protocol and does not independently encode a raw-dataset version.
- Inference/model artifacts are supplied, but complete training code and hyperparameters are not in this source tree.
- The historical Docker path is not used because direct host execution is required.
