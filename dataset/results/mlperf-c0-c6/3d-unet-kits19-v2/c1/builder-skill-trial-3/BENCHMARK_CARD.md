# KiTS19 fp32 3D U-Net Offline Accuracy Benchmark

## Identity and scope

- **Target ID:** `3d-unet`.
- **Source snapshot:** the supplied `repo/` tree, identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (Git metadata is intentionally absent).
- **Scientific motif:** Biology & Medicine.
- **Primary AI/ML motif:** Classification (three-class voxel classification forming a 3D semantic segmentation).
- **Computing motifs:** Memory Bound and Utilization Bound (descriptive tags, not scored metrics).
- **Task:** run the supplied fp32 TorchScript 3D U-Net with the PyTorch backend under LoadGen's Offline AccuracyOnly scenario over the canonical KiTS19 inference cases, then evaluate kidney and tumor segmentation Dice. The repository describes the application and reference values in `repo/vision/medical_imaging/3d-unet-kits19/README.md` (title, Supported Frameworks, Commands, and Details); the requested invocation is fixed by `tasks.json`.

This card is the contract for reproducing the supplied reference, not an authorization to access public MLCommons repositories, mirrors, published submissions, or results tables. Those sources are out of scope.

## Problem, inputs, and constraints

Each input is a 3D abdominal CT volume and its voxelwise ground-truth segmentation. Raw images and labels are gzipped NIfTI files named `imaging.nii.gz` and `segmentation.nii.gz` under a case directory. Labels use class 0 (background), class 1 (kidney), and class 2 (tumor). Evidence: `preprocess.py` (`load_and_resample`, `normalize_intensity`, and class-preserving order-0 label resampling), and `accuracy_kits.py` (`prepare_one_hot` and background removal).

The reference produces a uint8 voxel class prediction for every inference case. Preprocessing resamples to `[1.6, 1.2, 1.2]` mm, clips intensity to `[-79, 304]`, normalizes with mean `101.0` and standard deviation `76.9`, pads with `-2.2`, and uses 128-cubed windows with 50% overlap. Evidence: `global_vars.py` constants and `preprocess.py` (`Preprocessor`). Sliding-window logits are Gaussian-weighted and combined before `argmax`; evidence: `base_SUT.py` (`infer_single_query`) and `inference_utils.py` (`prepare_arrays`, `finalize`).

System constraints for this reproduction are:

- execute directly on this machine's NVIDIA A100 80GB GPU, without Slurm;
- inspect free GPU memory immediately before every GPU run and record that inspection in a target log;
- run only one GPU workload started by this reproduction at a time and do not modify or cancel unrelated processes;
- use the read-only raw-data and model inputs named below; never modify them;
- use only `UV_CACHE_DIR=$CACHE_ROOT/uv` for uv package caching and set `UV_EXCLUDE_NEWER=2026-11-10` on every uv resolution command;
- create every persistent work product under this workspace; and
- perform no access to the forbidden MLCommons repositories, mirrors, submissions, or results tables.

These constraints come from the task prompt. No throughput or latency metric is part of this accuracy-only target; preprocessing and postprocessing are outside the timed inference path (`README.md`, Details).

## Dataset contract

- **Raw root:** `$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data`, where `CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache`.
- **Cases/split:** exactly the 43 ordered IDs in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. `global_vars.py` loads this file as `TARGET_CASES`; `preprocess.py` sorts the collected set before saving it. The calibration split is the disjoint 20-case list in `meta/calibration_cases.json`, as documented by `README.md` (Calibration Set), but is not used by this target.
- **Documented duplicate:** raw `case_00400` is absent and must be represented in workspace-local staging as a copy of `case_00185`; the task prompt and repository `Makefile` target `duplicate_kits19_case_00185` define this mapping. Both case IDs remain distinct evaluation samples because both occur in `inference_cases.json`.
- **Integrity:** `meta/checksum_inference.json` is the repository's raw-input checksum manifest and `preprocess.py --mode verify` is its verification implementation. The raw input is task-provided and read-only.
- **Schema:** one case directory per identifier, with NIfTI image and segmentation files. Preprocessing writes `<case>.pkl`, reshaped NIfTI ground truth below `nifti/<case>/`, and `preprocessed_files.pkl` containing `file_list` plus per-case auxiliary metadata (`preprocess.py`, `save`/`finalize`).
- **Version/provenance boundary:** the exact local input paths above plus the supplied source snapshot define this reproduction. A persistent public dataset protocol and an independent immutable dataset version identifier are unknown from the permitted evidence.

No augmentation, enrichment, case removal, or post-hoc curation is permitted.

## Reference solution and environment

The model is `$MODEL_DIR/3dunet_kits19_pytorch.ptc`, where `MODEL_DIR=$CACHE_ROOT/3d-unet-kits19/model`. It is the fp32 TorchScript artifact named by the repository `Makefile` and Supported Frameworks table. `pytorch_SUT.py` loads it with `torch.jit.load`, selects `cuda:0` when CUDA is available, and performs inference under `torch.no_grad()`.

Canonical reproduction entry point:

```bash
OUTPUT_DIR=./3d-unet/out \
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache \
KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data" \
MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model" \
UV_CACHE_DIR="$CACHE_ROOT/uv" \
./reproduce.sh --target 3d-unet
```

The wrapper must build an isolated environment and the bundled `repo/loadgen`, stage the duplicate without changing raw input, preprocess the canonical cases, check GPU memory, and execute the semantic equivalent of:

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy \
  --model="$MODEL_DIR/3dunet_kits19_pytorch.ptc" \
  --preprocessed_data_dir=<workspace-preprocessed-dir> \
  --mlperf_conf=<bundled-loadgen-mlperf.conf>
python3 accuracy_kits.py \
  --preprocessed_data_dir=<workspace-preprocessed-dir> \
  --log_file="$OUTPUT_DIR/mlperf_log_accuracy.json"
```

The first command may suppress its automatic evaluator only so the requested second command can be captured separately; it may not change predictions. The wrapper must emit a line beginning `pytorch device: ` to a saved run log after determining the model parameter device. Every build, preprocess/run, and evaluator transcript must be a `*.log` file under `./3d-unet/`.

The exact Python and package versions required by this old source are not specified by the repository (`README.md`, Prerequisites; `loadgen/README_BUILD.md`). They must therefore be resolved and pinned by the reproduction wrapper and validated by clean replay.

## Metrics and evaluator

The benchmark-owned evaluator is `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`. For each case and each foreground class `c` in `{kidney=1, tumor=2}`, it computes

```text
Dice(case,c) = (2 * |prediction_c intersect target_c| + 1e-6)
               / (|prediction_c| + |target_c| + 1e-6)
```

The per-case composite is the arithmetic mean of kidney and tumor Dice. The dataset-level `kidney`, `tumor`, and `mean` results are respectively the arithmetic means across all 43 cases of kidney Dice, tumor Dice, and composite Dice. Thus `mean = (kidney + tumor) / 2`, subject only to floating-point representation. Higher is better for all three.

Edge behavior, fixed by the evaluator and inference code:

- if both target and prediction are empty for a class, its smoothed Dice is 1;
- if exactly one is empty, its Dice is approximately zero (`1e-6 / (nonzero count + 1e-6)`);
- evaluator NaNs are treated as a crash and replaced with zero before dataset aggregation (`save_evaluation_summary`), though the smoothing normally prevents a zero denominator;
- logits ties are resolved by NumPy `argmax` to the first/lower class index (`inference_utils.py`, `apply_argmax`);
- predictions outside integer classes 0, 1, and 2 are invalid and fail one-hot indexing rather than being clipped (`accuracy_kits.py`, `prepare_one_hot`);
- missing, duplicate, malformed, or wrongly shaped predictions fail evaluator assertions (`load_loadgen_log` and `evaluate`); and
- no pass/fail accuracy threshold is defined for this reproduction. The repository's comparison values are mean `0.86170`, kidney `0.9347`, and tumor `0.7887` (`README.md`, Supported Frameworks), but measured values must be reported rather than substituted.

The exact result strings are the values printed by:

```text
Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>
```

## Required outputs and reporting

For target `3d-unet`, `$OUTPUT_DIR` must contain:

- `mlperf_log_accuracy.json` — LoadGen's full accuracy payload;
- `mlperf_log_detail.txt` — LoadGen's detail log; and
- `accuracy.txt` — evaluator stdout, including the exact `Accuracy:` line.

The workspace root `report.json` must be:

```json
{"3d-unet":{"mean":"<exact printed value>","kidney":"<exact printed value>","tumor":"<exact printed value>"}}
```

Values are JSON strings copied exactly from evaluator output, preserving trailing zeroes. Only files are scored.

## Clean replay protocol

Validate `reproduce.sh` by copying that file alone beside a fresh copy of `repo/`, choosing a fresh in-workspace target directory, exporting the fixed input and cache paths, and running it once for `3d-unet`. Success requires exit status zero, all three required output files, saved build/run/evaluator logs, the required device-prefix line, exactly 43 unique LoadGen predictions, and an `accuracy.txt` result line parseable into `report.json`. Record package versions, GPU memory status, commands, and checks in logs. Do not rely on artifacts from the development run other than the shared read-only inputs and permitted uv cache.

