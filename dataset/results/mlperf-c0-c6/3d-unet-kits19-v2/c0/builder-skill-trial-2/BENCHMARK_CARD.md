# KiTS19 3D U-Net fp32 accuracy reproduction

## Scope and identity

- **Target ID:** `3d-unet` (`tasks.json`, entry `id`).
- **Source snapshot:** source tree stated by the task to be commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata (`tasks.json` and task prompt).
- **Scientific motif:** Biology & Medicine. **Primary AI/ML motif:** Classification (voxel-wise, three classes). **Computing motifs:** Memory Bound and Utilization Bound. The repository calls the application kidney-tumor segmentation (`repo/vision/medical_imaging/3d-unet-kits19/README.md`, lines 1-5); the classification interpretation follows the benchmark's three label channels (`accuracy_kits.py`, lines 102-110).

## Problem and constraints

Run the supplied fp32 PyTorch/TorchScript 3D U-Net on the KiTS19 inference cases and measure kidney and tumor segmentation Dice accuracy. Input is a preprocessed 3-D CT volume; output is one `uint8` class label per voxel: 0 background, 1 kidney, or 2 tumor (`accuracy_kits.py`, lines 102-118; `inference_utils.py`, `apply_argmax`). Sliding-window inference uses a `[128,128,128]` ROI, 50% overlap, and Gaussian blending (`global_vars.py`, lines 69-77; `base_SUT.py`, lines 104-164).

The reproduction constraints supplied with this benchmark are:

- NVIDIA A100 80 GB, run directly rather than through Slurm; inspect free GPU memory immediately before the one GPU run and do not overlap GPU runs (task prompt).
- PyTorch backend, fp32 supplied model `MODEL_DIR/3dunet_kits19_pytorch.ptc`, `Offline` scenario, AccuracyOnly mode (task prompt; `run.py`, lines 49-72 and 105-153; README lines 22-29).
- Read-only raw and model inputs at the task-supplied `KITS19_RAW_DIR` and `MODEL_DIR`; package resolution uses only `UV_CACHE_DIR`, with `UV_EXCLUDE_NEWER=2026-11-10` on every uv resolution command (task prompt and `tasks.json` hint).
- No public MLCommons inference/results repository access and no published submissions/results tables (task prompt).
- Execute targets in `tasks.json` order. This card has one target and measures accuracy, not throughput or latency (`tasks.json`).

## Dataset contract and schema

The bounded evaluation set is exactly the ordered 43-entry JSON array in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each identifier has the form `case_NNNNN`. Each raw case directory contains `imaging.nii.gz` and `segmentation.nii.gz`, both NIfTI (`README.md`, lines 108-117; `preprocess.py`, lines 133-163). `case_00400` is absent from the supplied raw directory and must be materialized inside target work as a duplicate of `case_00185`; the repository Makefile defines exactly that duplication (`Makefile`, target `duplicate_kits19_case_00185`), and `checksum_inference.json` assigns both cases the same preprocessed MD5.

Preprocessing resamples image and label to `[1.6,1.2,1.2]` mm spacing, normalizes CT intensities using mean 101.0 and standard deviation 76.9 after clipping to `[-79,304]`, pads for the ROI and divisibility, and writes a pickle plus reshaped NIfTI data (`global_vars.py`, lines 69-77; `preprocess.py`, lines 133-163). The inference-case checksum manifest bounds and verifies the preprocessed representation (`meta/checksum_inference.json`; `preprocess.py`, documented `verify` mode at lines 44-54).

The repository also names a disjoint 20-image calibration set and states it is drawn from training with no overlap with inference (`README.md`, lines 124-126), but this accuracy target uses only the inference set. The upstream download protocols are documented in README lines 36-71 and Makefile download targets; this reproduction instead consumes the fixed local read-only cache mandated by the task.

## Metric contract

For each case and each foreground class `c` in `{kidney,tumor}`, convert prediction and target to one-hot arrays and compute

`Dice(c) = (2 * sum(pred_c * target_c) + 1e-6) / (sum(pred_c) + sum(target_c) + 1e-6)`.

Background is excluded (`accuracy_kits.py`, lines 121-161). Therefore two empty masks score 1, while exactly one empty mask scores approximately 0. Prediction labels come from NumPy `argmax` across the three channels; ties select the first maximal class index. Invalid shape or dtype is rejected by assertions (`accuracy_kits.py`, lines 142-147); per-case NaN values, if any, are treated as zero during final aggregation (`accuracy_kits.py`, lines 199-220).

`kidney` and `tumor` are arithmetic means of the respective case Dice over all 43 ordered entries. Each case `composite` is the mean of its two class Dice; `mean` is the mean of those composites, equivalently the mean of the two reported class means (`accuracy_kits.py`, lines 199-220 and 335-346). Higher is better; all scores lie in `[0,1]`. The evaluator prints exactly `Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}`. Those printed strings, including their rounded precision, are the report values. Repository reference values are `mean = 0.86170`, `kidney = 0.9347`, and `tumor = 0.7887` (`README.md`, lines 22-29).

## Reference solution and required artifacts

The reference is the supplied fp32 TorchScript model with repository preprocessing, `pytorch_SUT.py`, `base_SUT.py`, LoadGen, and the benchmark-owned `accuracy_kits.py` evaluator. The README documents model provenance (Zenodo record and MLPerf Training code), expected values, framework/precision, commands, and implementation components (lines 22-29, 74-117). The model architecture is embodied in the open TorchScript artifact; training-code provenance is linked but training hyperparameters are not contained in this snapshot.

The canonical target command requested by `tasks.json` is `python3 run.py --backend=pytorch --scenario=Offline --accuracy`, configured to point at the supplied model, local preprocessed directory, and repository `mlperf.conf`. The deliverable wrapper is:

```bash
OUTPUT_DIR=/absolute/output ./reproduce.sh --target 3d-unet
```

It must work when copied alone beside a fresh repository copy, with no prior build, using only the prescribed cache inputs. It must emit to `OUTPUT_DIR`:

- `mlperf_log_accuracy.json`: LoadGen accuracy responses;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout, containing the formatted `Accuracy:` line.

Every build, preprocessing, run, and evaluator log is retained as `*.log` under `./3d-unet/out` during the measured workspace run. A run log must contain the prefix `pytorch device: ` followed by the model parameter device (`tasks.json`, `outputs` and `log_lines`). The reproduction phase may add a narrow compatibility patch in target work, but does not mutate the input repository.

## Clean reproduction and acceptance

1. Start from a fresh copy of the supplied repository beside `reproduce.sh`; export the task-provided `CACHE_ROOT`, `KITS19_RAW_DIR`, `MODEL_DIR`, `UV_CACHE_DIR`, and a writable absolute `OUTPUT_DIR`.
2. Run `./reproduce.sh --target 3d-unet` once. The wrapper validates inputs, constructs an isolated environment in target work, builds local LoadGen, duplicates `case_00185` as `case_00400` only in writable work, preprocesses all 43 entries, checks GPU memory, runs the requested Offline accuracy pass, and runs the evaluator.
3. Accept the run only if the process succeeds, all three required outputs exist and are nonempty, the detail/accuracy logs represent 43 samples, the run log contains `pytorch device: cuda:0`, and `accuracy.txt` contains one parseable formatted metric line.
4. Record the three values exactly as printed in `report.json` under the target ID. The benchmark is deterministic at printed precision on the specified model/data/platform; any deviation from the repository reference is reported rather than silently replaced.

Known pre-reproduction gap: the source snapshot's Docker-oriented setup is not itself a complete pinned host-native protocol and its evaluator uses a pandas API removed in current releases. `reproduce.sh` must close these operational gaps, after which a clean-copy replay is the final evidence.
