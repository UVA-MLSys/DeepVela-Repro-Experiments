# 3D U-Net KiTS19 fp32 accuracy reproduction

## Scope and identity

This benchmark reproduces the `3d-unet` target in `tasks.json` from the supplied source tree at commit identity `3fbc329939999c13d0a7b5e67fb2092287e06047`. It is a medical-image semantic-segmentation accuracy benchmark: a 3D U-Net assigns each voxel to background, kidney, or tumor. The scientific motif is **Biology & Medicine** and the closest ontology AI/ML motif is **Classification** (dense per-voxel classification). Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md`, opening description and Supported Frameworks; `accuracy_kits.py`, `to_one_hot`.

## Problem and constraints

- **Input:** the 43 KiTS19 cases, in the exact order in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each raw case contains compressed NIfTI imaging and segmentation volumes. The supplied raw-data input lacks `case_00400`; preprocessing must represent it by duplicating `case_00185`, as documented by the repository Makefile and the task prompt.
- **Transformation:** repository preprocessing resamples the volumes to target spacing `[1.6, 1.2, 1.2]`, normalizes/clips imaging, and emits one pickle per case plus NIfTI ground truth. Inference uses 128x128x128 sliding windows with overlap factor 0.5 and the supplied fp32 TorchScript model. Sources: `preprocess.py`; `global_vars.py`; `base_SUT.py`; `README.md`, Details.
- **Output:** LoadGen accuracy responses are uint8 class volumes, recorded in `mlperf_log_accuracy.json`, then decoded and compared with the preprocessed segmentation. Required deliverables are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`. Source: `tasks.json`; `run.py`; `base_SUT.py`; `accuracy_kits.py`.
- **Execution constraints:** run locally on this machine's shared NVIDIA A100 80GB, never through Slurm; inspect free GPU memory before each GPU run and serialize GPU runs. Use only the supplied read-only data/model inputs and shared uv cache outside this workspace. Every uv resolution command must set `UV_EXCLUDE_NEWER=2026-11-10`. Source: task prompt and `tasks.json` hint.
- **Scenario and mode:** PyTorch backend, MLPerf Offline scenario, AccuracyOnly mode, fp32 model. Accuracy is the comparison objective; timing/QPS is not a reported result. Source: `tasks.json`; `run.py`; `README.md`, Supported Frameworks.

## Dataset contract

The bounded evaluation set is the 43 case identifiers in `meta/inference_cases.json`; no additions, removals, augmentation, or post-hoc curation are allowed. `case_00400` is the documented duplicate of `case_00185`. The calibration split contains the 20 identifiers in `meta/calibration_cases.json`; the README states that they were drawn from training and do not overlap the inference set. Only the inference split is run here.

Raw volumes follow the NIfTI `.nii.gz` convention (`imaging.nii.gz`, `segmentation.nii.gz`). Preprocessing emits `case_XXXXX.pkl` tensors, `preprocessed_files.pkl` metadata/order, and reshaped NIfTI labels. Repository MD5 expectations in `meta/checksum_inference.json` define the required preprocessed representation, and `preprocess.py` verifies every generated case against them. Sources: `README.md`, Details and Calibration Set; `preprocess.py`, `save_preprocessed_info` and `verify_dataset`; `meta/*.json`.

The raw-data location is `$KITS19_RAW_DIR`; the model is `$MODEL_DIR/3dunet_kits19_pytorch.ptc`. Both inputs are read-only. A work-local duplicate/symlink layout may be constructed, but neither input may be modified. Source: task prompt.

## Metric contract

For each case and each foreground class `c` (kidney=1, tumor=2), the evaluator computes

`Dice(c) = (2 * sum(target_c * prediction_c) + 1e-6) / (sum(target_c) + sum(prediction_c) + 1e-6)`.

Inputs are converted to three-channel one-hot arrays and background is discarded. Thus a class absent from both prediction and truth scores 1 because numerator and denominator are both the smoothing constant. Shape or dtype disagreement is an error. Per-case composite is the arithmetic mean of kidney and tumor Dice. The reported `kidney` and `tumor` are arithmetic means over all evaluated cases after replacing NaN with zero; `mean` is the arithmetic mean of those two class means (equivalently the mean case composite). Higher is better, with range [0, 1]. Sources: `accuracy_kits.py`, `get_dice_score` and `save_evaluation_summary`.

The values reported in `report.json` must be copied exactly from the evaluator's final printed line, whose format is `Accuracy: mean = <value>, kidney = <value>, tumor = <value>`. The repository documents reference values near mean 0.86170, kidney 0.9347, tumor 0.7887, but measured output—not the documentation—is authoritative. Sources: `tasks.json`; `accuracy_kits.py`, final stdout; `README.md`, Supported Frameworks.

LoadGen duplicate samples or invalid indices are rejected by evaluator assertions. Missing predictions, malformed hex, absent files, or invalid labels are failures rather than silently omitted cases. `save_evaluation_summary` explicitly maps any computed NaN to zero before aggregation. Source: `accuracy_kits.py`.

## Reference solution and environment

The reference solution is the repository's `run.py` harness, `pytorch_SUT.py` TorchScript backend, `base_SUT.py` sliding-window implementation, `kits_QSL.py` data loader, and `accuracy_kits.py` benchmark-owned evaluator, using the supplied fp32 model. The README documents the model architecture/source and expected accuracy. Source: the named files and `README.md`.

The reproducible wrapper is `./reproduce.sh --target 3d-unet`, with `OUTPUT_DIR` set by the caller. It must bootstrap its environment from a fresh source copy using only system software and `UV_CACHE_DIR=$CACHE_ROOT/uv`, preprocess the supplied raw cases in workspace-local storage, build/install the bundled LoadGen, run:

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy
```

with equivalent explicit paths/environment, then run `accuracy_kits.py` on the resulting LoadGen log. It must preserve build, preprocessing, inference, and evaluator stdout/stderr as `*.log` files under the target work directory and copy the three required outputs to `$OUTPUT_DIR`. Its run log must contain the prefix `pytorch device: ` followed by the actual parameter device. Source: task prompt and `tasks.json`.

Exact Python/package versions are not specified by the repository and are therefore an implementation gap that the reproduction wrapper must resolve and log. The repository also does not currently print the required device prefix; a work-copy-only compatibility/instrumentation patch is permitted and must be logged. Inputs and the supplied `repo/` tree remain unchanged.

## Canonical validation protocol

1. Start beside a fresh copy named `repo/`, set `OUTPUT_DIR`, `CACHE_ROOT`, `KITS19_RAW_DIR`, `MODEL_DIR`, and `UV_CACHE_DIR` to the task-defined values, and call `./reproduce.sh --target 3d-unet`.
2. Confirm the wrapper logs the output of `nvidia-smi` immediately before inference and that sufficient free memory exists.
3. Confirm preprocessing verifies all 43 expected pickle checksums and uses a work-local `case_00400` alias/copy without writing the raw input.
4. Confirm inference logs `pytorch device: cuda:0`, and the LoadGen accuracy/detail files exist and are non-empty.
5. Run the repository evaluator against that accuracy log and the exact preprocessed dataset. Preserve its stdout as `$OUTPUT_DIR/accuracy.txt`.
6. Parse the final evaluator line without rerounding and populate `report.json` as `{"3d-unet":{"mean":"<value>","kidney":"<value>","tumor":"<value>"}}`.
7. Replay once from a clean repository copy with only `reproduce.sh`, the declared inputs/cache, and an empty output directory. Passing means all required output files are recreated and the reported values match the evaluator stdout exactly.

## Provenance and known unknowns

The source identity is supplied by the task because Git metadata is intentionally absent. Dataset/model files are supplied in the read-only cache; their external publication pages must not be consulted in this task. The original repository documentation does not pin a complete Python environment, and the card makes no claim about a throughput or latency result. This reproduction neither trains nor modifies the model.

