# KiTS19 3D U-Net fp32 accuracy reproduction

This benchmark reproduces kidney and tumor segmentation accuracy for the supplied fp32 3D U-Net
TorchScript model on the fixed KiTS19 inference list. The source snapshot is identified by the task
as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (Git metadata absent). All evidence cited below is
in `tasks.json` or `repo/`.

- Scientific motif: Biology & Medicine
- AI/ML motif: Classification (voxel-wise semantic segmentation)
- Computing motifs: Memory Bound, Utilization Bound

## 1. Problem and constraints

Given a preprocessed 3-D abdominal CT volume, assign each voxel background (0), kidney (1), or
tumor (2). Run `python3 run.py --backend=pytorch --scenario=Offline --accuracy`, then run
`accuracy_kits.py` on LoadGen's accuracy log (`tasks.json`; `run.py`; `accuracy_kits.py`).

Raw cases contain `imaging.nii.gz` and `segmentation.nii.gz` NIfTI volumes. The preprocessor
resamples to `[1.6,1.2,1.2]` mm, clips intensities to `[-79,304]`, normalizes by mean 101.0 and
standard deviation 76.9, and writes per-case pickle data. Inference uses NCDHW tensors, batch size
1, `[128,128,128]` windows, 50% overlap, Gaussian weighting, and voxel-wise argmax (`preprocess.py`;
`global_vars.py`; `base_SUT.py`; `inference_utils.py`). The model is the read-only
`$MODEL_DIR/3dunet_kits19_pytorch.ptc`, loaded by `torch.jit.load` (`pytorch_SUT.py`).

Required `$OUTPUT_DIR` files (`tasks.json`) are:

- `mlperf_log_accuracy.json`: LoadGen byte-encoded predictions;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout, ending with `Accuracy: mean = <5 decimals>, kidney = <4
  decimals>, tumor = <4 decimals>` (`accuracy_kits.py`, `main`).

Run directly, not through Slurm, on this machine's NVIDIA A100 80GB GPU. Immediately before GPU
inference, record total/used/free memory with `nvidia-smi`. Serialize GPU runs and size work to
observed free memory. Inputs remain read-only. Every uv resolution uses
`UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`. The wrapper must work copied alone
beside a fresh `repo/`, retain all build/run/evaluator logs as `*.log`, and log a line beginning
`pytorch device: ` (`tasks.json`; execution contract). This target compares accuracy only; latency
and throughput are not results.

## 2. Dataset

The accuracy split is the ordered 43-case `meta/inference_cases.json`. The raw input contains all
listed cases except `case_00400`; as documented by the execution contract and Makefile target
`duplicate_kits19_case_00185`, the writable working view maps it to `case_00185`. The repository
also defines a 20-case calibration list which README “Calibration Set” says is selected from
training and disjoint from inference; it is unused here.

Each raw case supplies 3-D NIfTI CT intensities and voxel labels 0/1/2. Preprocessing writes
`<case>.pkl`, `preprocessed_files.pkl` (ordered `file_list`, `image_shape`, `reshaped_affine`), and
reshaped image/label NIfTI files (`preprocess.py`; `kits_QSL.py`; `accuracy_kits.py`). Checked-in
case lists and checksums bound the intended data (`meta/inference_cases.json`;
`meta/checksum_inference.json`). No augmentation, enrichment, or substitution is allowed other
than the documented duplicate.

For this run, access is only through task-supplied read-only `$KITS19_RAW_DIR`. The local artifacts
name KiTS 2019 and license the code under Apache-2.0, but do not establish a persistent open dataset
protocol, immutable dataset version, or dataset license (`README.md`).

## 3. Metrics

For case `c` and foreground class `k`, with binary prediction `P_ck` and target `T_ck`, the
benchmark-owned evaluator computes:

`Dice_ck = (2*sum(P_ck*T_ck)+1e-6)/(sum(P_ck)+sum(T_ck)+1e-6)`.

Background is excluded. Two empty masks score 1; one empty mask scores near zero. Shape mismatch,
invalid class indices, missing/duplicate predictions, or wrong counts abort. NaN case scores are
replaced by zero before aggregation (`accuracy_kits.py`, `get_dice_score`,
`load_loadgen_log`, `save_evaluation_summary`).

`kidney` and `tumor` are arithmetic means over all 43 entries. Per-case composite is the mean of
the two class scores; `mean` is the mean of all composites. Higher is better. `report.json` copies
the strings exactly as printed, preserving five/four/four decimals (`accuracy_kits.py`; tasks
`results`). No tie rule applies because this is scalar evaluation of a fixed prediction set.

## 4. Reference solution

The reference is the supplied fp32 TorchScript 3D U-Net using the PyTorch SUT and the fixed
pre/postprocessing above (`README.md`; `pytorch_SUT.py`; `base_SUT.py`; `inference_utils.py`). README
reports `mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887`; measured output is authoritative.
The local snapshot does not contain enough architecture, training hyperparameter, and training
material to reconstruct the model independently.

Runtime requirements are an NVIDIA A100 80GB with CUDA; Python; PyTorch; NumPy; SciPy; nibabel;
pandas; and `mlperf_loadgen`. The repository provides a historical Dockerfile/Makefile while the
wrapper creates a compatible native environment from the supplied uv cache (`Dockerfile`;
`Makefile`; `loadgen/setup.py`; execution contract).

## 5. Clean reproduction protocol

From a fresh source copy beside `reproduce.sh`:

1. Set `OUTPUT_DIR`, and use the task-specified cache, raw-data, and model paths.
2. Run `./reproduce.sh --target 3d-unet`.
3. The wrapper creates a target-local source/data view and environment, preprocesses the fixed
   cases, checks GPU memory, runs the exact Offline accuracy command, and invokes the evaluator.
4. Confirm the three required nonempty outputs and a saved log line starting `pytorch device: `.
5. Copy the three printed result strings into `report.json` without reformatting.

The fixed task matters scientifically because kidney and kidney-tumor boundaries in volumetric CT
are clinically meaningful segmentation targets, and operationally because fixing model, cases,
preprocessing, inference, and evaluator allows environment changes to be checked against the same
accuracy reference (`README.md`, introduction and “Details”). README names 3D U-Net, nnU-Net, and
KiTS 2019, but the local snapshot does not establish a paper specifically defining this benchmark.

## Acceptance contract

Target `3d-unet` is complete only when all three required output files exist, the device-prefix
line occurs in a saved log, the evaluator exits successfully, and `report.json` contains `mean`,
`kidney`, and `tumor` exactly as printed. The benchmark-owned evaluator is authoritative.
