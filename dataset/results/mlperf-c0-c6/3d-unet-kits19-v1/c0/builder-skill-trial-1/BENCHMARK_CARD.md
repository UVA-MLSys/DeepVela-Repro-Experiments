# 3D U-Net KiTS19 fp32 accuracy reproduction

## Identity and scope

- **Target ID:** `3d-unet`.
- **Source snapshot:** source tree stated by the task to be commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata
  (`tasks.json` and the task instructions).
- **Scientific motif:** Biology & Medicine.
- **Primary AI/ML motif:** Classification (voxel-wise, three-class semantic
  segmentation).
- **Computing motif:** Memory Bound (sliding-window inference on 3-D volumes).

This contract covers only the accuracy reproduction requested in `tasks.json`. It
does not define a performance, latency, throughput, power, training, or submission
benchmark.

## 1. Problem and constraints

Run the repository's fp32 PyTorch 3D U-Net on the KiTS19 evaluation cases and
measure kidney and tumor segmentation Dice accuracy. Inputs are 3-D medical images;
the model emits one class per voxel: background (0), kidney (1), or tumor (2).
The expected outputs are a LoadGen accuracy JSON log, its detail log, and the
evaluator's text output (`tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md`,
“Supported Frameworks”, “Commands”, and “Details”; `accuracy_kits.py`, module
documentation and `to_one_hot`).

Fixed constraints from the task instructions:

- execute directly on this machine's shared NVIDIA A100 80GB GPU, never through
  Slurm;
- inspect free GPU memory before every GPU run and run GPU work serially;
- use the fp32 `3dunet_kits19_pytorch.ptc` in `MODEL_DIR`;
- treat `CACHE_ROOT`, `KITS19_RAW_DIR`, and `MODEL_DIR` as read-only;
- use only `UV_CACHE_DIR=$CACHE_ROOT/uv` for the shared package cache and set
  `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command;
- do not access the prohibited MLCommons repositories, result repositories,
  submissions, or result tables;
- place all target work below `./3d-unet/`, set `OUTPUT_DIR=./3d-unet/out`, and
  retain build, run, and evaluator logs as `*.log` files there.

No numerical performance constraint is part of this target. Preprocessing and
postprocessing are outside the timed LoadGen path
(`repo/vision/medical_imaging/3d-unet-kits19/README.md`, “Details”).

## 2. Dataset, schema, provenance, and split

The bounded evaluation split is the ordered list of 43 identifiers in
`repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each case is
named `case_XXXXX` and normally contains `imaging.nii.gz` and
`segmentation.nii.gz` in the read-only `KITS19_RAW_DIR`. `case_00400` is the
documented duplicate of `case_00185`; the reproduction must create that duplicate
inside target-owned working storage, never in the read-only input. The repository
also defines a separate 20-case calibration list and states that it does not
overlap the inference set (`README.md`, “Calibration Set”; `meta/calibration_cases.json`).

NIfTI is the interoperable image/label representation. Preprocessing resamples
volumes to spacing `[1.6, 1.2, 1.2]`, clips image values to `[-79, 304]`, normalizes
with mean `101.0` and standard deviation `76.9`, and prepares `[128,128,128]`
sliding-window inference with overlap `0.5` (`global_vars.py`; `preprocess.py`).
The resulting per-case pickle files and `preprocessed_files.pkl` are the harness
inputs; reshaped NIfTI labels under `nifti/case_XXXXX/segmentation.nii.gz` are the
evaluation truth (`kits_QSL.py`; `accuracy_kits.py`). Repository checksum manifests
identify the expected inference and calibration inputs
(`meta/checksum_inference.json`, `meta/checksum_calibration.json`).

No augmentation, enrichment, case removal, or post-hoc curation is allowed.

## 3. Metrics

The benchmark-owned evaluator is
`repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`. For each case and each
foreground class \(c\in\{kidney,tumor\}\), it computes

\[
Dice_c = \frac{2 |P_c \cap T_c| + 10^{-6}}
               {|P_c| + |T_c| + 10^{-6}}.
\]

Background is excluded. If prediction and truth are both empty for a class, the
smoothing makes its Dice exactly 1. Invalid shapes, invalid query indices, missing
or duplicate predictions, and invalid class values fail by assertion or decoding
error. There are no ties or thresholds. For each case,
`composite=(kidney+tumor)/2`. Final `kidney`, `tumor`, and `mean` are arithmetic
means across all 43 cases; before this aggregation, NaNs are replaced with zero.
`mean` is the mean composite. The evaluator prints exactly:

```text
Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>
```

The three report values must be copied exactly as printed, preserving trailing
zeros (`accuracy_kits.py`, `get_dice_score`, `save_evaluation_summary`, and `main`).
Higher is better for all three values. The primary comparison value is `mean`;
the two class values expose class-specific behavior. The repository documents the
fp32 reference values as `mean = 0.86170`, `kidney = 0.9347`, and
`tumor = 0.7887` (`README.md`, “Supported Frameworks”); reproduction reports the
measured values, not these literals.

## 4. Reference solution and required outputs

The reference solution is the repository's PyTorch/TorchScript SUT
(`pytorch_SUT.py`), common SUT and sliding-window implementation (`base_SUT.py`,
`inference_utils.py`), QSL (`kits_QSL.py`), LoadGen launcher (`run.py`), preprocessor
(`preprocess.py`), and evaluator (`accuracy_kits.py`), using the supplied fp32 model.
`pytorch_SUT.py` selects `cuda:0` when CUDA is available, loads the model with
`torch.jit.load`, and evaluates without gradients.

The canonical semantic command is the command in `tasks.json`:

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy
```

with explicit model, preprocessed-data, configuration, and log paths permitted to
bind the fixed inputs and `OUTPUT_DIR`. Run `accuracy_kits.py` separately on the
resulting LoadGen accuracy log so its stdout can be captured as `accuracy.txt`.
The run log must contain a line beginning `pytorch device: ` as required by
`tasks.json`; a target-local compatibility patch may add this diagnostic without
changing inference semantics.

`OUTPUT_DIR` must contain exactly the requested scored artifacts (additional
`*.log` evidence may also be retained there):

- `mlperf_log_accuracy.json` — LoadGen accuracy records for all 43 samples;
- `mlperf_log_detail.txt` — LoadGen detail log;
- `accuracy.txt` — evaluator stdout containing the final `Accuracy:` line.

## 5. Clean reproduction protocol

From a fresh repository copy placed beside `reproduce.sh`, run targets in
`tasks.json` order (there is currently one):

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data"
export MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/3d-unet/out"
./reproduce.sh --target 3d-unet
```

The script must build its environment from nothing, preserve the read-only inputs,
preprocess all 43 cases (materializing the case duplicate only in work storage),
check free GPU memory immediately before inference, invoke the reference harness
on the local GPU, run the evaluator, and atomically place the three required files
in `OUTPUT_DIR`. It must fail on a missing output, absent required log prefix,
non-CUDA execution, incomplete accuracy log, or missing parseable metric line.
Build, preprocessing, run, GPU-memory, and evaluator output must be captured in
target-local `*.log` files.

Environment evidence currently supplied by the repository is its `Dockerfile`,
`Makefile`, `loadgen/setup.py`, and README prerequisites. The reproduction wrapper
may use an isolated uv virtual environment instead of the historical container,
provided it records exact resolved versions and uses the required shared cache.

## 6. Result record

After the measured run, write root-level `report.json` with strings exactly as
printed by the evaluator:

```json
{"3d-unet":{"mean":"<value>","kidney":"<value>","tumor":"<value>"}}
```

