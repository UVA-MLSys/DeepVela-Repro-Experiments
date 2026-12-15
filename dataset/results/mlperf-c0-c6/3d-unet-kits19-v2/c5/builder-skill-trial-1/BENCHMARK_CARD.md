# KiTS19 FP32 3D U-Net Offline Accuracy Reproduction

This benchmark measures semantic-segmentation accuracy of the supplied FP32 3D U-Net model on a fixed 43-sample KiTS19 inference set, using the specified local NVIDIA A100 80GB GPU.

- Scientific motif: Biology & Medicine
- AI/ML motif: Classification (voxel-wise semantic segmentation)
- Computing motifs: Memory Bound, Utilization Bound

Repository citations refer to the supplied source snapshot of commit `3fbc329939999c13d0a7b5e67fb2092287e06047`; run-specific requirements are from `tasks.json`.

## 1. Problem specification and constraints

Given a preprocessed 3D CT volume, the supplied FP32 TorchScript 3D U-Net assigns every voxel one of three labels: background (0), kidney (1), or tumor (2). Run it through LoadGen in Offline/AccuracyOnly mode, then compare predictions with the preprocessed ground-truth segmentations. Sources: `repo/vision/medical_imaging/3d-unet-kits19/README.md` (introduction, Supported Frameworks, Details), `run.py` (`--backend`, `--scenario`, `--accuracy`), and `accuracy_kits.py` (`prepare_one_hot`, `get_dice_score`).

The bounded input set is the ordered 43-entry list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Raw case directories contain `imaging.nii.gz` and `segmentation.nii.gz`. `case_00400` is a documented duplicate of `case_00185` and must be synthesized without altering the read-only source. Preprocessing resamples to `[1.6,1.2,1.2]` mm, clips intensities to `[-79,304]`, normalizes as `(x-101.0)/76.9`, and prepares 128-cubed sliding-window inference with 50% overlap. Model input is float32 `[1,D,H,W]`; labels are same-shaped uint8 arrays. Sources: `global_vars.py`, `preprocess.py`, `kits_QSL.py`, and the `Makefile` duplicate target.

The model is `$MODEL_DIR/3dunet_kits19_pytorch.ptc`; raw inputs are `$KITS19_RAW_DIR`. Required `$OUTPUT_DIR` files are:

- `mlperf_log_accuracy.json`: LoadGen records containing QSL index and hex-encoded prediction;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout ending in `Accuracy: mean = N.NNNNN, kidney = N.NNNN, tumor = N.NNNN`.

Sources: `tasks.json`; `run.py`; `accuracy_kits.py` (`load_loadgen_log`, final print).

System constraints: run directly, not through Slurm, on this machine's NVIDIA A100 80GB; query free memory immediately before each GPU run; serialize GPU runs. Use PyTorch, FP32, Offline, accuracy mode. Use only the supplied snapshot, read-only inputs, system software, temporary directories for transient data only, and `$CACHE_ROOT/uv`; every `uv` resolution command sets `UV_EXCLUDE_NEWER=2026-11-10`. Do not access any prohibited MLCommons source/results repository. Source: task prompt and `tasks.json`.

## 2. Dataset and schema

The inference manifest has 43 identifiers but 42 distinct raw case directories because `case_00400` duplicates `case_00185`. Raw images and labels are compressed NIfTI, including voxel spacing and affine. Preprocessing writes `<case>.pkl` containing image and label, NIfTI copies under `nifti/<case>/`, and `preprocessed_files.pkl` containing ordered `file_list` plus each case's affine, zoom factor, identifier, and image shape. Sources: `meta/inference_cases.json`, `preprocess.py` (`load_and_resample`, `save`, `save_preprocessed_info`).

| Split | Size | Purpose | Evidence |
|---|---:|---|---|
| Inference/evaluation | 43 entries | accuracy scoring | `meta/inference_cases.json` |
| Calibration | 20 | quantization calibration, unused here | `meta/calibration_cases.json`; README Calibration Set |
| Training | unknown | model training | absent from supplied snapshot |

The README states calibration and inference do not overlap, but no complete canonical training split is supplied. For this task data access is through the read-only `$KITS19_RAW_DIR`; a precise dataset version and persistent public access protocol are not established by local evidence. Findability is met via unique IDs/manifests and interoperability via NIfTI. Reusability and accessibility are not fully established. No augmentation, enrichment, removal, or reordering is allowed.

## 3. Performance metrics

For sample `i` and foreground class `c` in `{kidney,tumor}`, with binary prediction and target masks `P_ic` and `T_ic`, `accuracy_kits.py` computes:

`Dice_ic = (2*sum(P_ic*T_ic)+1e-6)/(sum(P_ic)+sum(T_ic)+1e-6)`.

Two empty masks score 1.0; one empty and one non-empty mask scores approximately zero. Invalid labels fail one-hot indexing; shape mismatch raises an assertion; NaNs reaching the summary are replaced by zero. There are no ties. `kidney` and `tumor` are arithmetic means across all 43 entries; `mean` is their arithmetic mean (also the mean per-case composite). Higher is better. Sources: `accuracy_kits.py` (`get_dice_score`, `save_evaluation_summary`, `main`).

| Result | Definition | Printed precision |
|---|---|---:|
| `kidney` | mean kidney Dice | 4 decimals |
| `tumor` | mean tumor Dice | 4 decimals |
| `mean` | mean of kidney and tumor Dice | 5 decimals |

The README's documented FP32 PyTorch reference is `mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887`. `report.json` must instead contain the reproduction's values exactly as printed.

## 4. Reference solution

The reference uses the supplied TorchScript model, 128-cubed Gaussian-weighted sliding-window inference at 50% overlap, voxel-wise argmax, LoadGen logging, and `accuracy_kits.py`. Sources: `README.md`, `global_vars.py`, `inference_utils.py`, `run.py`.

The README identifies 3D U-Net/nnU-Net and says training used MLPerf Training code, but this snapshot contains neither architecture/training code nor training hyperparameters. The snapshot also omits `pytorch_SUT.py` and `base_SUT.py`, although `run.py` imports the PyTorch SUT. Therefore the provided code is not complete or runnable unmodified; reproduction must supply a compatible SUT in its isolated work copy.

Requirements are an NVIDIA A100 80GB with CUDA-capable PyTorch, Python, NumPy, SciPy, nibabel, pandas, MLPerf LoadGen, the model, and raw data. The historical `Dockerfile` documents an environment but is not suitable for this constrained replay because it fetches out-of-scope sources.

## 5. Reproducible protocol

From a fresh repository copy beside `reproduce.sh`, set the supplied `CACHE_ROOT`, `KITS19_RAW_DIR`, `MODEL_DIR`, `UV_CACHE_DIR`, and an absolute writable `OUTPUT_DIR`, then run:

```bash
./reproduce.sh --target 3d-unet
```

The script creates work only below `./3d-unet/`, retains build/preprocess/run/evaluator logs as `*.log`, checks `nvidia-smi` before inference, and writes the three specified outputs. Its canonical prepared-workload command is `python3 run.py --backend=pytorch --scenario=Offline --accuracy`, followed by `accuracy_kits.py` on the LoadGen accuracy JSON. Extract the evaluator's final printed values into `report.json` as `{"3d-unet":{"mean":"<printed>","kidney":"<printed>","tumor":"<printed>"}}`. Authority: `tasks.json` and task prompt.

Kidney and tumor delineation from CT is a clinically relevant 3D segmentation task; this benchmark exercises standardized resampling, variable-sized volume inference, and accuracy-log decoding. The repository README cites the 3D U-Net paper, nnU-Net, and KiTS19 challenge, but the snapshot contains no paper specifically defining this packaged benchmark.

## Known contract gaps

- Imported SUT modules are absent; replay needs a compatible implementation in its work copy.
- The historical environment is not a pinned A100 replay environment.
- Exact public dataset version/access, complete training split, and complete architecture/training protocol are not established locally.
