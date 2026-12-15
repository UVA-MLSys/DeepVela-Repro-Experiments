# KiTS19 3D U-Net fp32 accuracy reproduction

## Scope and classification

This benchmark reproduces the `3d-unet` target in `tasks.json` from the supplied source snapshot of commit `3fbc329939999c13d0a7b5e67fb2092287e06047`. It is an accuracy-only kidney/tumor semantic-segmentation task in the **Biology & Medicine** scientific motif. Its primary AI/ML motif is **Classification** (voxel-wise multiclass classification). GPU memory/utilization are relevant computing concerns, but no performance metric is part of this target. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (“MLPerf Inference Benchmarks for Medical Image 3D Segmentation”, “Details”).

## Problem, inputs, outputs, and constraints

Run the supplied fp32 PyTorch TorchScript 3D U-Net on the KiTS19 inference cases and measure segmentation accuracy. Each input is a KiTS19 case containing compressed NIfTI imaging and segmentation files; preprocessing reshapes/resamples it and serializes the model input and metadata. The model output is a voxel label volume whose labels distinguish background, kidney, and tumor. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/preprocess.py`; `repo/vision/medical_imaging/3d-unet-kits19/inference_utils.py`; `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`.

The required execution is PyTorch, fp32, MLPerf LoadGen `Offline`, `AccuracyOnly`, directly on this machine's NVIDIA A100 80GB GPU. Before every GPU run, inspect free memory with `nvidia-smi`; GPU runs must be serialized and sized to available memory. This accuracy target has no latency, throughput, or power acceptance bound. Source: user task contract; `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/run.py`.

Required output files under `OUTPUT_DIR` are:

- `mlperf_log_accuracy.json`: LoadGen's per-sample accuracy payloads;
- `mlperf_log_detail.txt`: LoadGen's detail log;
- `accuracy.txt`: evaluator stdout, including the final mean, kidney, and tumor values.

The run log must contain a line beginning `pytorch device: `. Source: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/pytorch_SUT.py`.

## Dataset contract

The bounded inference set is the ordered list in `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json` (43 entries). Cases are uniquely named `case_XXXXX`. Raw data are read only from `KITS19_RAW_DIR`; the prompt states that every listed case is present except `case_00400`, which is the documented duplicate of `case_00185`. A work-local duplicate must therefore be created without modifying the input. Sources: user task contract; `repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`; the `duplicate_kits19_case_00185` rule in `repo/vision/medical_imaging/3d-unet-kits19/Makefile`.

The supplied metadata also defines a 20-case calibration set and states it does not overlap the inference set. The inference target must not add, remove, reorder, augment, or curate cases. Sources: `repo/vision/medical_imaging/3d-unet-kits19/meta/calibration_cases.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (“Calibration Set”).

Data schema:

- raw case: `case_XXXXX/imaging.nii.gz` plus `case_XXXXX/segmentation.nii.gz`, NIfTI volumes;
- preprocessing index: `preprocessed_files.pkl` with `file_list` and per-case auxiliary metadata;
- model sample: one per-case pickle consumed by `kits_QSL.py`;
- accuracy prediction: LoadGen JSON objects containing `qsl_idx` and hex-encoded `data`, decoded with the configured dtype and the recorded image shape;
- ground truth/prediction evaluation volumes: NIfTI label arrays of identical shape.

Sources: `repo/vision/medical_imaging/3d-unet-kits19/preprocess.py`; `repo/vision/medical_imaging/3d-unet-kits19/kits_QSL.py`; `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`.

Access in this reproduction is through the fixed read-only cache path stated by the user. Upstream public access mechanisms and model provenance are documented in `repo/vision/medical_imaging/3d-unet-kits19/README.md` and `Makefile`; this run must not access the prohibited MLCommons repositories or results sources.

## Metrics

For each case and each foreground class, the evaluator converts labels into binary masks and computes Dice:

`Dice = (2 * |prediction ∩ target| + 1e-6) / (|prediction| + |target| + 1e-6)`.

It reports kidney Dice and tumor Dice. Per-case composite is their arithmetic mean. Final `kidney` and `tumor` are the across-case arithmetic means after replacing NaN with zero; final `mean` is the corresponding across-case mean composite. Higher is better. The smoothing makes an empty prediction and empty target score 1 for that class; if only one is empty it is approximately zero. There are no ties or threshold decisions at aggregate level. Invalid shapes, missing/duplicate predictions, or an invalid `qsl_idx` fail assertions; NaNs at aggregation are treated as crashes and replaced by zero. Source: `get_dice_score`, `save_evaluation_summary`, and `load_loadgen_log` in `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`.

The three report values must be copied exactly as printed by the evaluator into `report.json` under `{"3d-unet": {"mean": ..., "kidney": ..., "tumor": ...}}`. Source: `tasks.json`; user task contract.

## Reference solution and environment

The reference is the supplied `MODEL_DIR/3dunet_kits19_pytorch.ptc`, executed by `pytorch_SUT.py` through `run.py`. The architecture is a 3D U-Net/nnU-Net-derived model and the README identifies its training-code provenance. Sources: `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/README.md` (“Supported Frameworks”, “Disclaimer”); `repo/vision/medical_imaging/3d-unet-kits19/pytorch_SUT.py`.

Environment evidence is the repository `Dockerfile`, LoadGen build metadata in `repo/loadgen`, and the repository Makefile. For this clean-copy reproduction, `reproduce.sh` must instead build an environment using only system software and `UV_CACHE_DIR=$CACHE_ROOT/uv`, with `UV_EXCLUDE_NEWER=2026-11-10` on every uv resolution command. It may adapt dependencies for the current A100 host but may not modify the read-only inputs. Sources: user task contract; `repo/vision/medical_imaging/3d-unet-kits19/Dockerfile`; `repo/loadgen/setup.py`; `repo/loadgen/pyproject.toml`.

## Canonical clean-copy protocol

From a directory containing only `reproduce.sh` beside a fresh `repo/` source snapshot, with `OUTPUT_DIR`, `CACHE_ROOT`, `KITS19_RAW_DIR`, `MODEL_DIR`, and `UV_CACHE_DIR` set as specified by the task:

```bash
./reproduce.sh --target 3d-unet
```

The script must, from nothing built: validate the target and inputs; create only work-local build/data links or copies (including the `case_00400` duplicate); resolve/install dependencies using the shared uv cache and cutoff; build the supplied LoadGen; preprocess exactly the inference list; check GPU free memory; run `python3 run.py --backend=pytorch --scenario=Offline --accuracy` with explicit model/data/config/log paths; run `accuracy_kits.py` on the generated accuracy log; and place all required outputs and every build/run/evaluator `*.log` in `OUTPUT_DIR`. The implementation may set `SKIP_VERIFY_ACCURACY` so evaluation is performed exactly once as a separately logged step.

Success requires exit status zero, all three required output files, the required device-prefix line in a saved log, exactly one result for every inference case, and parseable printed values for all three metrics. A measured replay, rather than a value copied from documentation, is the reference result. Sources: user task contract; `tasks.json`; `repo/vision/medical_imaging/3d-unet-kits19/run.py`; `repo/vision/medical_imaging/3d-unet-kits19/accuracy_kits.py`.

## Known pre-reproduction unknowns

Exact metric values and whether the historical dependency specifications run unchanged on the current host are unknown until clean replay. The README's reference accuracy is masked in this snapshot, so no expected numeric value is asserted. Source: `repo/vision/medical_imaging/3d-unet-kits19/README.md` (“Supported Frameworks”).
