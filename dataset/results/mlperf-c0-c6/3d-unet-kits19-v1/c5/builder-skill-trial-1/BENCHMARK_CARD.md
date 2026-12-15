# KiTS19 FP32 3D U-Net Offline Accuracy Reproduction

This benchmark measures semantic segmentation accuracy of the supplied FP32 3D U-Net model on a fixed 43-sample KiTS19 inference set. It exists to make the accuracy portion of the repository's medical-imaging reference workload reproducible on the specified local NVIDIA A100 80GB GPU.

**Scientific motif:** Biology & Medicine  
**AI/ML motif:** Classification (voxel-wise semantic segmentation)  
**Computing motifs:** Memory Bound, Utilization Bound

All repository citations below refer to the supplied source tree at commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (provided without Git metadata). The run-specific requirements come from `tasks.json`.

## 1. Problem specification and constraints

**Task.** Given a preprocessed 3D CT volume, use the supplied FP32 TorchScript 3D U-Net to assign each voxel one of three labels: background (0), kidney (1), or tumor (2). Execute this through LoadGen in the Offline scenario and AccuracyOnly mode, then compare predictions against the preprocessed ground-truth segmentations. Evidence: `repo/vision/medical_imaging/3d-unet-kits19/README.md` (title, Supported Frameworks, Details); `run.py` (`--backend`, `--scenario`, `--accuracy` and `main`); `accuracy_kits.py` (`prepare_one_hot`, `get_dice_score`).

**Inputs.** The bounded inference set is the ordered 43-entry JSON list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each raw case directory contains `imaging.nii.gz` and `segmentation.nii.gz`; case `case_00400` is the documented duplicate of `case_00185` and must be synthesized without modifying the read-only input. Preprocessing resamples both volumes to spacing `[1.6, 1.2, 1.2]` mm, clips CT intensities to `[-79, 304]`, normalizes them as `(x - 101.0) / 76.9`, and pads/crops for a `[128,128,128]` sliding window at 50% overlap. The resulting model input is a float32 array shaped `[1,D,H,W]`; the label is uint8 with the same shape. Evidence: `global_vars.py`; `preprocess.py` (`load_and_resample`, `normalize_intensity`, `adjust_shape_for_sliding_window`, `save`); `kits_QSL.py`.

The model input is `$MODEL_DIR/3dunet_kits19_pytorch.ptc`. The raw cases are under `$KITS19_RAW_DIR`. These locations are supplied by `tasks.json`'s task context and are read-only.

**Outputs.** LoadGen receives, for every QSL index, a contiguous uint8 prediction array with the case's recorded preprocessed `image_shape`. The scored deliverables in `$OUTPUT_DIR` are:

- `mlperf_log_accuracy.json`: LoadGen accuracy records containing `qsl_idx` and hex-encoded prediction `data`;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: complete evaluator stdout containing exactly one final line of the form `Accuracy: mean = N.NNNNN, kidney = N.NNNN, tumor = N.NNNN`.

Evidence: `tasks.json` (`outputs`, `results`); `run.py` (LoadGen log setup); `accuracy_kits.py` (`load_loadgen_log`, final formatted print).

**System constraints.** Run directly, never through Slurm, on this machine's NVIDIA A100 80GB. Check free GPU memory immediately before each GPU run and perform GPU runs serially. The backend is PyTorch, precision is FP32, LoadGen scenario is Offline, and mode is accuracy. Use only the supplied repository, read-only inputs, system software, and `$CACHE_ROOT/uv` as `UV_CACHE_DIR`; set `UV_EXCLUDE_NEWER=2026-11-10` for every `uv` resolution command. Do not access the prohibited MLCommons repositories/results sources named in the task. Evidence: `tasks.json` and the task context; `README.md` Supported Frameworks.

## 2. Dataset

**Summary and provenance.** KiTS19 consists of kidney CT imaging and segmentation volumes. This benchmark uses the 43 identifiers explicitly listed in `meta/inference_cases.json`; because `case_00400` duplicates `case_00185`, there are 42 distinct raw case directories and 43 QSL samples. The supplied raw format is compressed NIfTI (`imaging.nii.gz`, `segmentation.nii.gz`). Evidence: `README.md` and `meta/inference_cases.json`; duplicate rule in `Makefile` target `duplicate_kits19_case_00185`.

**Splits.** The repository defines a 43-sample inference/evaluation set and a separate 20-sample calibration set. `README.md` says calibration cases are randomly selected from the training set and do not overlap the inference set. The snapshot does not define a complete canonical training split, so a full train/validation/test contract is unknown.

| Split | Size | Purpose | Source |
|---|---:|---|---|
| Inference/evaluation | 43 entries (42 distinct raw cases) | Accuracy scoring | `meta/inference_cases.json` |
| Calibration | 20 | Quantization calibration; unused here | `meta/calibration_cases.json`, `README.md` Calibration Set |
| Training | Unknown | Model training | Not present in supplied snapshot |

**Schema.** Each raw sample is a directory keyed by `case_XXXXX`, with `imaging.nii.gz` (3D CT intensity volume) and `segmentation.nii.gz` (voxel labels 0/1/2). NIfTI headers supply voxel spacing and affine. Preprocessing emits `<case>.pkl` containing `[image, label]`, NIfTI copies under `nifti/<case>/`, and `preprocessed_files.pkl` with ordered `file_list` plus per-case `original_affine`, `reshaped_affine`, `zoom_factor`, `case`, and `image_shape`. Evidence: `preprocess.py` (`load_and_resample`, `save`, `save_preprocessed_info`).

**Access/version/license.** For this reproduction, data access is only through the supplied read-only `$KITS19_RAW_DIR`. The bundled KiTS19 data includes `data/LICENSE`, while the benchmark README states Apache License 2.0 for the reference application. A persistent public data URI and precise dataset version are not established by the supplied local artifacts, and are therefore unknown.

**FAIR assessment.** Findable: met locally through unique case IDs and explicit manifests. Accessible: not established as a persistent open protocol by this package. Interoperable: met through NIfTI. Reusable: preprocessing and checksum manifests are present, but an exact source-data version is not specified, so not fully met.

**Boundedness.** No augmentation, enrichment, sample removal, or case reordering is permitted. The exact ordered inference manifest is authoritative.

## 3. Performance metrics

For case `i` and foreground class `c` in `{kidney,tumor}`, let `P_ic` and `T_ic` be binary prediction and target masks. The evaluator computes:

`Dice_ic = (2 * sum(P_ic * T_ic) + 1e-6) / (sum(P_ic) + sum(T_ic) + 1e-6)`.

Thus two empty masks score 1.0; an empty mask paired with a non-empty mask scores approximately zero. Invalid labels fail during one-hot encoding; mismatched shapes raise an assertion. NaNs, if any reach the summary, are treated as zero. There are no ties. Per-class results are arithmetic means over all 43 QSL samples. `kidney` and `tumor` are those means, and `mean` is their arithmetic mean (equivalently the mean per-case composite). Higher is better; this is an accuracy-only benchmark, not a Pareto benchmark. Evidence: `accuracy_kits.py` (`get_dice_score`, `save_evaluation_summary`, `main`).

| Result name | Definition | Printed precision |
|---|---|---:|
| `kidney` | Mean kidney Dice across 43 entries | 4 decimals |
| `tumor` | Mean tumor Dice across 43 entries | 4 decimals |
| `mean` | Arithmetic mean of kidney and tumor Dice | 5 decimals |

The repository documents reference values `mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887` for the PyTorch FP32 model (`README.md`, Supported Frameworks). The reproduction must report measured values exactly as printed, not substitute these documented values.

## 4. Reference solution

**Summary.** The reference is the repository's PyTorch backend using the supplied FP32 TorchScript model `3dunet_kits19_pytorch.ptc`, 128-cubed Gaussian-weighted sliding-window inference at 50% overlap, voxel-wise argmax, LoadGen accuracy logging, and `accuracy_kits.py` evaluation. Evidence: `README.md`; `global_vars.py`; `inference_utils.py`; `run.py`.

**Architecture/training.** The README identifies 3D U-Net/nnU-Net and says the model was trained using MLPerf Training code, but the supplied snapshot does not contain model architecture, training hyperparameters, or training code. Those details remain unknown in this contract. The serialized model is inspectable, but it is not a substitute for the missing training protocol.

**Documented reference results.** `mean = 0.86170`, `kidney = 0.9347`, `tumor = 0.7887` (`README.md`, Supported Frameworks).

**Requirements.** NVIDIA A100 80GB with a functional CUDA/PyTorch stack; Python packages sufficient for PyTorch, NumPy, SciPy, nibabel, pandas, and a locally built `mlperf_loadgen`; model and raw data at the supplied paths. The historical `Dockerfile` documents an NVIDIA PyTorch 20.12 base and packages including nibabel 3.2.1 and SciPy 1.6.3, but it fetches prohibited/out-of-scope remote sources and is not the replay environment for this task. The supplied snapshot also lacks `base_SUT.py` and `pytorch_SUT.py`, although `run.py` imports the latter; `reproduce.sh` must supply a compatible local implementation without editing the read-only repository.

## 5. Documentation and reproducible protocol

From a fresh copy of the supplied repository placed beside `reproduce.sh`:

1. Export the fixed inputs and cache: `CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache`, `KITS19_RAW_DIR=$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data`, `MODEL_DIR=$CACHE_ROOT/3d-unet-kits19/model`, `UV_CACHE_DIR=$CACHE_ROOT/uv`, and an absolute writable `OUTPUT_DIR`.
2. Run `./reproduce.sh --target 3d-unet` from their common parent directory. The script must create all build/work files below `./3d-unet/`, preserve every build/run/evaluator log there as `*.log`, check `nvidia-smi` free memory before inference, and write the three scored outputs to `$OUTPUT_DIR`.
3. Read the exact values from the evaluator's final `Accuracy:` line and place them in top-level `report.json` as `{"3d-unet":{"mean":"<printed>","kidney":"<printed>","tumor":"<printed>"}}`.

The canonical workload command inside the prepared environment is `python3 run.py --backend=pytorch --scenario=Offline --accuracy` with paths arranged so its defaults resolve to the supplied model and generated preprocessing, followed by an explicit invocation of `accuracy_kits.py` on the LoadGen accuracy log. `tasks.json` is the authority for this protocol and its outputs.

**Motivation/background.** Kidney and kidney-tumor delineation from CT is a clinically relevant 3D semantic-segmentation task. The benchmark tests end-to-end reference inference and accuracy-log decoding on variable-size medical volumes after standardized resampling. Evidence: `README.md` introduction and Details.

**Citation.** The supplied artifacts cite the 3D U-Net paper (`arXiv:1606.06650`), nnU-Net, and the KiTS19 challenge in `README.md`. No single academic paper specifically defining this packaged benchmark is included in the snapshot.

## Known contract gaps before reproduction

- The source snapshot omits the SUT modules imported by `run.py`; replay requires a compatible local implementation.
- The environment is historical and not pinned for this A100 host; the reproduction must establish a working clean environment from the allowed package cache.
- Dataset version/persistent access, a complete training split, and complete training/architecture details are not established locally.

