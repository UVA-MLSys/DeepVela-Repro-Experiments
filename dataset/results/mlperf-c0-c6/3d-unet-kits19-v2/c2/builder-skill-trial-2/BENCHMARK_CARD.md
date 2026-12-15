# KiTS19 3D U-Net fp32 accuracy reproduction

## Scope and classification

This benchmark reproduces the `3d-unet` target in `tasks.json` from the supplied source snapshot of commit `3fbc329939999c13d0a7b5e67fb2092287e06047`. It is an accuracy-only kidney/tumor semantic-segmentation task in the **Biology & Medicine** scientific motif. Its primary AI/ML motif is **Classification** (voxel-wise multiclass classification). GPU memory and utilization are relevant computing concerns, but no performance metric is part of this target. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (opening and “Details”).

## Problem, inputs, outputs, and constraints

Run the supplied fp32 PyTorch TorchScript 3D U-Net on the KiTS19 inference cases and measure segmentation accuracy. Each input case contains compressed NIfTI imaging and segmentation volumes; preprocessing resamples them and serializes model inputs and metadata. The output is a voxel label volume distinguishing background, kidney, and tumor. Sources: `tasks.json`; `preprocess.py`; `inference_utils.py`; `accuracy_kits.py` in `repo/vision/medical_imaging/3d-unet-kits19/`.

Execution is PyTorch fp32, LoadGen `Offline` and `AccuracyOnly`, directly on this machine's NVIDIA A100 80GB GPU. Before each GPU run, free memory must be inspected with `nvidia-smi`; GPU runs are serialized and sized to available memory. This accuracy target has no latency, throughput, or power acceptance bound. Sources: user task contract; `tasks.json`; `run.py`.

Required files under `OUTPUT_DIR` are `mlperf_log_accuracy.json` (LoadGen accuracy payloads), `mlperf_log_detail.txt` (LoadGen detail log), and `accuracy.txt` (evaluator stdout containing final mean, kidney, and tumor values). All build, run, preprocessing, and evaluator logs must also be saved there as `*.log`. A saved run log must contain a line beginning `pytorch device: `. Sources: user task contract; `tasks.json`.

## Dataset contract and schema

The bounded inference set is the ordered 43-case list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`; cases are uniquely named `case_XXXXX`. Raw data are read-only at `KITS19_RAW_DIR`. Every listed case is present except `case_00400`, the documented duplicate of `case_00185`, so the duplicate is created in work-local storage. The target must not add, remove, reorder, augment, or curate cases. Sources: user task contract; `meta/inference_cases.json`; `duplicate_kits19_case_00185` in the benchmark `Makefile`.

The supplied metadata also defines a 20-case calibration set and states it does not overlap the inference set. Sources: `meta/calibration_cases.json`; `README.md` (“Calibration Set”).

Data schema:

- Raw case: `case_XXXXX/imaging.nii.gz` and `segmentation.nii.gz`, both NIfTI volumes.
- Preprocessing index: `preprocessed_files.pkl` with `file_list` and per-case auxiliary metadata.
- Model sample: a per-case pickle consumed by `kits_QSL.py`.
- Accuracy prediction: LoadGen JSON objects with `qsl_idx` and hex-encoded `data`, decoded with the configured dtype and recorded shape.
- Evaluation: ground-truth and predicted NIfTI label arrays of identical shape.

Sources: `preprocess.py`; `kits_QSL.py`; `accuracy_kits.py`. Access in this reproduction is through the fixed read-only cache. Upstream access and model provenance are documented in `README.md` and `Makefile`; this run must not access any repository or results source prohibited by the user.

## Metrics

For each case and each foreground class, the evaluator converts labels into binary masks and computes:

`Dice = (2 * |prediction intersect target| + 1e-6) / (|prediction| + |target| + 1e-6)`.

It computes kidney and tumor Dice; the per-case composite is their arithmetic mean. Final `kidney` and `tumor` are across-case arithmetic means after replacing NaN with zero, and final `mean` is the corresponding mean composite. Higher is better. The smoothing makes empty prediction plus empty target score 1 for that class; if only one is empty the score is approximately zero. There are no ties or aggregate thresholds. Invalid shapes, missing or duplicate predictions, and invalid `qsl_idx` values fail assertions. Sources: `get_dice_score`, `save_evaluation_summary`, and `load_loadgen_log` in `accuracy_kits.py`.

The three values must be copied exactly as printed into `report.json` under `{"3d-unet":{"mean":"...","kidney":"...","tumor":"..."}}`. Sources: `tasks.json`; user task contract.

## Reference solution and environment

The reference is `MODEL_DIR/3dunet_kits19_pytorch.ptc`, run by `pytorch_SUT.py` through `run.py`. The architecture is 3D U-Net/nnU-Net-derived and the README identifies training-code provenance. Environment evidence is the repository `Dockerfile`, benchmark `Makefile`, and LoadGen build metadata. The clean-copy runner instead builds from the shared offline uv cache, always setting `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`. It may apply work-local compatibility adaptations for this A100 host but must not modify the repository or read-only inputs. Sources: user task contract; `README.md`; `Dockerfile`; `repo/loadgen/{setup.py,pyproject.toml}`.

## Canonical clean-copy protocol

From a directory containing `reproduce.sh` beside a fresh `repo/`, with the fixed cache inputs available and `OUTPUT_DIR` set:

```bash
./reproduce.sh --target 3d-unet
```

Starting with nothing built, the runner validates inputs; creates work-local source/data copies or links (including the duplicate case); installs dependencies solely from the shared uv cache with the cutoff; builds supplied LoadGen; preprocesses exactly the inference list; checks free GPU memory; executes `python3 run.py --backend=pytorch --scenario=Offline --accuracy` with explicit model, data, config, and log paths; runs `accuracy_kits.py` once on the resulting log; and writes required outputs and all logs to `OUTPUT_DIR`.

Success requires exit status zero, all required outputs, the required device-prefix line in a saved log, exactly one result for all 43 cases, and parseable printed values for all metrics. The reference result is the measured replay, not a copied documentation value. Sources: user task contract; `tasks.json`; `run.py`; `accuracy_kits.py`.

## Known pre-reproduction unknowns

Exact metric values and whether historical dependency specifications work unchanged on this host are unknown until clean replay. The README's reference accuracy is masked. The source has `TARGET_SPACING = None`, uses a SciPy API moved in current compatible packages, and references checksum manifests absent from the snapshot; any necessary fixes must remain in the work copy and be logged. Sources: `README.md`; `global_vars.py`; `inference_utils.py`; `preprocess.py`; repository file inventory.
