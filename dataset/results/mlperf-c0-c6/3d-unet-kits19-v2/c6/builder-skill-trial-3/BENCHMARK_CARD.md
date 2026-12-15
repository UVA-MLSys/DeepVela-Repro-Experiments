# KiTS19 3D U-Net Accuracy Reproduction Benchmark

This contract defines the `3d-unet` target in `tasks.json` for source snapshot commit `3fbc329939999c13d0a7b5e67fb2092287e06047`. It measures foreground segmentation accuracy of an fp32 3D U-Net on KiTS19 CT volumes.

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (dense voxel classification/segmentation)  
**Computing motif:** Memory Bound

## 1. Problem specification and constraints

Given preprocessed 3D CT volumes, predict one uint8 class per voxel: background (0), kidney (1), or tumor (2). Run the supplied TorchScript fp32 model with PyTorch through LoadGen in `Offline` accuracy mode and report mean, kidney, and tumor Dice exactly as printed by `accuracy_kits.py`. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (Supported Frameworks, Commands, Details); `run.py`; `accuracy_kits.py`.

The run must execute directly on this machine's shared NVIDIA A100 80GB GPU, never via Slurm; inspect free GPU memory immediately before each GPU run and serialize GPU work. Use the read-only model and raw data supplied in the task, the shared uv cache only, and set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command. The scored outputs are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt` under `OUTPUT_DIR`; all build, run, and evaluator logs must also be `*.log` files there. Source: user task and `tasks.json`.

This is an accuracy benchmark. `Offline` is fixed but no latency or throughput result is scored.

## 2. Dataset

The bounded evaluation split is the ordered 43-case list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each identifier is `case_NNNNN`, with raw NIfTI files:

```text
KITS19_RAW_DIR/case_NNNNN/imaging.nii.gz
KITS19_RAW_DIR/case_NNNNN/segmentation.nii.gz
```

`case_00400` is the task-documented duplicate of `case_00185` and is absent from the raw cache; reproduction must expose that duplicate workspace-locally without modifying the input. Source: task prompt; `meta/inference_cases.json`; Makefile target `duplicate_kits19_case_00185`.

Preprocessing clips CT intensity to [-79, 304], normalizes with mean 101.0 and standard deviation 76.9, resamples to spacing `[1.6,1.2,1.2]`, and pads for `[128,128,128]` sliding windows with 50% overlap. Samples and metadata are serialized as pickle; reshaped images and labels are also NIfTI. Expected checksums are in `meta/checksum_inference.json`. Sources: `global_vars.py`; `preprocess.py`; README Details.

The repository also defines a 20-case calibration list and states that it is disjoint from inference; this target evaluates only the inference list. Training data are outside this reproduction. Source: README Calibration Set and `meta/calibration_cases.json`.

FAIR status: case IDs and the fixed list make instances findable; NIfTI is interoperable; the pinned source, checksums, and preprocessing code support reuse. This task supplies only a local cache and does not establish a persistent open access protocol. No augmentation or enrichment is allowed beyond the documented `case_00400` duplicate.

## 3. Performance metrics

For case `i` and foreground class `c`, the evaluator computes

```text
Dice(i,c) = (2 * sum(target(i,c) * prediction(i,c)) + 1e-6)
            / (sum(target(i,c)) + sum(prediction(i,c)) + 1e-6)
```

After one-hot conversion, background is excluded. Two empty masks score 1; one empty mask scores approximately 0; mismatched shape or dtype asserts. NaNs are replaced with zero during aggregation. Kidney and tumor are arithmetic means across cases; `mean` is their arithmetic mean. Higher is better, and ranking ties need no special handling. The exact output format is `Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}`. Source: `accuracy_kits.py` functions `get_dice_score`, `save_evaluation_summary`, and `main`.

The README's fp32 expectation is mean 0.86170, kidney 0.9347, tumor 0.7887. These are reference expectations, not report values; `report.json` must use the fresh evaluator output.

## 4. Reference solution

The reference implementation comprises `run.py`, `base_SUT.py`, `pytorch_SUT.py`, `kits_QSL.py`, `inference_utils.py`, `preprocess.py`, and `accuracy_kits.py`, using `MODEL_DIR/3dunet_kits19_pytorch.ptc`. The model loads on `cuda:0` when CUDA is available, enters evaluation mode, applies Gaussian-weighted overlapping-window inference, normalizes accumulated logits, and reduces by argmax. Sources: those files and README Details.

Canonical semantics after setup and preprocessing are:

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy --model="$MODEL_DIR/3dunet_kits19_pytorch.ptc"
python3 accuracy_kits.py --log_file="$OUTPUT_DIR/mlperf_log_accuracy.json" --preprocessed_data_dir=<workspace-path>
```

The run log must contain a line beginning `pytorch device: `. The wrapper may make compatibility fixes in its workspace-local source copy, but must not modify `repo` or scientific computation. Source: `tasks.json`.

## 5. Documentation and reproducible protocol

From a clean copy containing only `repo` and `reproduce.sh`, set `OUTPUT_DIR=./3d-unet/out` and run `./reproduce.sh --target 3d-unet`. The wrapper must create its workspace environment from `UV_CACHE_DIR`, copy source locally, create the documented duplicate mapping, preprocess all 43 cases, check current GPU memory, run one GPU inference, run the evaluator, and validate all required artifacts and log prefixes.

The final report schema is:

```json
{"3d-unet":{"mean":"<five decimals>","kidney":"<four decimals>","tumor":"<four decimals>"}}
```

The task exists to provide a reproducible systems-and-accuracy baseline for 3D medical segmentation on the specified hardware. Scientific background: kidney and tumor masks in volumetric CT are compared by spatial overlap. The repository README is the available citation/documentation source; the snapshot contains no explicit benchmark-paper citation.

## Known limitations

The snapshot does not specify a persistent public data protocol, raw-data release identifier, benchmark paper citation, or a complete modern host-native dependency lockfile. The reproduction wrapper pins a compatible environment without claiming to repair those upstream documentation gaps.
