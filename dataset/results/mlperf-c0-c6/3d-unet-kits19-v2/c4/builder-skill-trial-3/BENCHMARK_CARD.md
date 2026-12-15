# KiTS19 3D U-Net fp32 accuracy reproduction

This benchmark measures semantic-segmentation accuracy of the supplied fp32 TorchScript 3D U-Net on the fixed KiTS19 inference set. It formalizes the single target in `tasks.json` for direct execution on the specified NVIDIA A100 80GB host.

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (voxel-wise semantic classification)  
**Computing motifs:** Memory Bound, Utilization Bound

## 1. Problem specification and constraints

**Task.** Given a 3-D abdominal CT volume, produce a same-volume voxel label map: background (0), kidney (1), or tumor (2). Run `python3 run.py --backend=pytorch --scenario=Offline --accuracy` with the supplied fp32 model, then evaluate its LoadGen accuracy log. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (overview and Commands); `accuracy_kits.py` (`to_one_hot`, `main`).

**Inputs.** The bounded evaluation set is the 43 identifiers in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each raw case contains `imaging.nii.gz` and `segmentation.nii.gz`. The absent `case_00400` is the task-documented duplicate of `case_00185`; all other cases are supplied read-only under `$KITS19_RAW_DIR`. Preprocessing resamples to `[1.6, 1.2, 1.2]` mm, clips CT intensity to `[-79, 304]`, normalizes with mean `101.0` and standard deviation `76.9`, pads for 128-cubed windows, and serializes image, label, and metadata. Sources: task specification; `global_vars.py`; `preprocess.py`; `meta/checksum_inference.json`.

**Outputs.** Inference emits one uint8 label volume per query in `mlperf_log_accuracy.json`. Required files are `$OUTPUT_DIR/mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`. The evaluator prints `Accuracy: mean = <five decimals>, kidney = <four decimals>, tumor = <four decimals>`. `run.log` must contain `pytorch device: ` followed by the actual parameter device. Sources: `tasks.json`; `accuracy_kits.py` (`load_loadgen_log`, final print); `run.py` (LoadGen logging).

**Constraints.** Execute directly, not through Slurm, on this shared A100 80GB machine. Inspect free memory immediately before GPU execution and serialize GPU work. Use only the supplied read-only inputs, system software, and `$CACHE_ROOT/uv`; set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command. Do not access the prohibited MLCommons sources. Source is the metadata-free snapshot of commit `3fbc329939999c13d0a7b5e67fb2092287e06047`. Sources: task specification; `tasks.json` hint.

## 2. Dataset

KiTS19 abdominal CT imaging and expert segmentation use NIfTI. The scored inference/evaluation manifest has 43 unique case identifiers. A separate 20-case calibration manifest is not used; the README says it was randomly selected from training and does not overlap inference. The original training split is not enumerated in supplied artifacts. Sources: `README.md` (Supported Frameworks, Calibration Set); `meta/inference_cases.json`; `meta/calibration_cases.json`.

| Split | Size | Purpose |
|---|---:|---|
| Inference/evaluation | 43 | Scored fp32 accuracy |
| Calibration | 20 | Quantization calibration; unused here |
| Training | Unknown | Model training; not reproduced |

**Schema.** Each raw case directory contains `imaging.nii.gz` (3-D CT intensities plus affine/voxel metadata) and `segmentation.nii.gz` (same-space labels 0/1/2). Preprocessing writes `<case>.pkl`, NIfTI copies, and `preprocessed_files.pkl` with `file_list` plus per-case affine, zoom, and shape metadata. Sources: `preprocess.py` (`load_and_resample`, `save`, `save_preprocessed_info`); `kits_QSL.py`.

**Provenance and FAIR status.** Unique case IDs and a fixed manifest make instances findable. NIfTI is interoperable. The pinned source, preprocessing code, manifest, and checksums make this local task reusable. Persistent public dataset access and dataset licensing are not established by supplied local artifacts, so Accessible is not met. A complete canonical train/validation/test split is also not established. Sources: task specification; `README.md` (License); `meta/checksum_inference.json`.

No augmentation, enrichment, or case substitution is allowed except materializing `case_00400` from the specified `case_00185` duplicate inside target-local work.

## 3. Performance metrics

For case `c` and foreground class `k`, with prediction set `P(c,k)` and ground-truth set `G(c,k)`:

`Dice(c,k) = (2 * |P(c,k) intersect G(c,k)| + 1e-6) / (|P(c,k)| + |G(c,k)| + 1e-6)`.

Two empty sets score 1; one empty and one non-empty scores approximately zero. Predictions outside integer labels `{0,1,2}` fail one-hot conversion rather than being clipped. Voxel-wise `argmax` eliminates ties. `kidney` and `tumor` are arithmetic means of their 43 per-case Dice values; `mean` is their arithmetic mean. Values are reported exactly as evaluator stdout: mean to five decimals and class values to four. Higher is better for every result. Sources: `accuracy_kits.py` (`get_dice_score`, `save_evaluation_summary`, `main`); `inference_utils.py` (`finalize`).

Accuracy is the only comparison dimension; hardware and execution requirements are constraints.

## 4. Reference solution

Use `$MODEL_DIR/3dunet_kits19_pytorch.ptc`, the fp32 TorchScript model, with the repository PyTorch SUT. It performs 128 x 128 x 128 sliding-window inference at 50% overlap, combines patches with its normalization map, and takes voxel-wise argmax. The artifacts identify 3D U-Net/nnU-Net ancestry and a training-code source, but do not locally provide complete architecture and training hyperparameters. Sources: `README.md`; `pytorch_SUT.py`; `base_SUT.py`; `global_vars.py`; `inference_utils.py`.

The repository reference value is masked. Canonical measured values belong in `report.json` exactly as printed. Requirements are an A100 with sufficient free memory, CUDA-capable PyTorch, Python, NumPy, SciPy, nibabel, pandas, and the locally built included LoadGen binding. `Dockerfile` documents the historical environment; `reproduce.sh` creates a pinned uv environment. Sources: `README.md`; `Dockerfile`; `loadgen/setup.py`; task specification.

## 5. Reproduction protocol

From a directory containing a fresh `repo/` snapshot and `reproduce.sh`, set the supplied `CACHE_ROOT`, `KITS19_RAW_DIR`, `MODEL_DIR`, `UV_CACHE_DIR`, and absolute `OUTPUT_DIR`, then run `./reproduce.sh --target 3d-unet` once. The wrapper must create target-local work, build the environment and included LoadGen, create the documented duplicate only locally, preprocess all 43 cases, inspect GPU memory, run the requested Offline accuracy command, and invoke `accuracy_kits.py` on its log. It repairs in the private work copy two source defects evidenced in `pytorch_SUT.py` and `accuracy_kits.py`: missing required device logging and missing creation of the evaluator's subsequently selected `mean` row.

Validate the three required output files, the exact accuracy line, and the `pytorch device: ` prefix. Save all build, preprocessing, run, and evaluator logs as `*.log` under `./3d-unet/out`; copy the printed values verbatim to `report.json` under `3d-unet`. Sources: task specification; `tasks.json`.

Kidney and renal-tumor delineation in volumetric CT is a medical-image segmentation problem. This target tests reproducibility of the end-to-end preprocessing, LoadGen serialization, inference, and class-sensitive Dice evaluation path. The README cites the 3D U-Net paper (`arXiv:1606.06650`), nnU-Net, and KiTS19, but supplied artifacts do not contain a complete preferred benchmark citation. Source: `README.md` (overview and Details).
