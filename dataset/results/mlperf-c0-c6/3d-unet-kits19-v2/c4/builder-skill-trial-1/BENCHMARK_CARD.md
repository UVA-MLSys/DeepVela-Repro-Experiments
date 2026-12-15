# KiTS19 3D U-Net FP32 accuracy reproduction

## Identity and scope

- **Source snapshot:** the supplied `repo/` tree, identified by the task as commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047` with Git metadata removed.
- **Target ID:** `3d-unet` (`tasks.json`, entry `id`).
- **Scientific motif:** Biology & Medicine.
- **Primary AI/ML motif:** Classification (dense, three-class voxel classification / semantic
  segmentation).
- **Computing motif:** Memory Bound (3-D sliding-window inference keeps image, three-channel result,
  normalization map, and patches resident; `base_SUT.py`, `infer_single_query`).

This card contracts only the single accuracy target in `tasks.json`; it is not an MLPerf performance
submission and does not report latency or throughput.

## Problem and constraints

Run the supplied FP32 TorchScript 3D U-Net on the 43 KiTS19 evaluation entries in
`repo/vision/medical_imaging/3d-unet-kits19/meta/inference_cases.json`. Each input is a 3-D CT
volume. The output is a dense `uint8` segmentation with labels 0 (background), 1 (kidney), and 2
(tumor). This interpretation and the kidney/tumor task are documented by
`README.md` (title, Supported Frameworks, and Details) and `accuracy_kits.py` (`to_one_hot`).

The canonical target command is the `tasks.json` command:

```bash
python3 run.py --backend=pytorch --scenario=Offline --accuracy
```

followed by `accuracy_kits.py` on LoadGen's accuracy log. The implementation may supply explicit
paths for the model, preprocessed data, configuration, and evaluator inputs without changing the
scientific operation.

System constraints imposed by the task are: execute directly on this host's NVIDIA A100 80GB GPU,
never through Slurm; query free GPU memory immediately before each GPU run; serialize GPU runs; use
the read-only raw dataset and model under the stated `CACHE_ROOT`; set `UV_CACHE_DIR` to the shared
cache and `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution; and keep all persistent generated
files in this workspace. `pytorch_SUT.py` selects `cuda:0` whenever CUDA is available.

The acceptance log must contain a line beginning `pytorch device: ` (`tasks.json`, `log_lines`).
The supplied SUT chooses a device but does not print it (`pytorch_SUT.py`, constructor), so a minimal
reproduction-only logging repair is required.

## Dataset contract

The read-only raw source is:

```text
$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data/
  case_XXXXX/
    imaging.nii.gz
    segmentation.nii.gz
```

NIfTI is the interoperable medical-imaging format consumed by `preprocess.py` via nibabel. Case IDs
are canonical identifiers. The exact ordered evaluation split is the 43-element
`meta/inference_cases.json`; `global_vars.py` loads this list as `TARGET_CASES`. The separate
20-case calibration split is `meta/calibration_cases.json`; the README's Calibration Set section
states it is randomly selected from training and has no overlap with inference. No augmentation,
case addition, or case removal is permitted.

The raw cache intentionally lacks `case_00400`. Per the task and Makefile target
`duplicate_kits19_case_00185`, it is the documented duplicate of `case_00185`; the preprocessing
input must expose an in-workspace `case_00400` copy or symlink without modifying the cache. Both IDs
remain distinct evaluation samples and therefore have equal weight in the final macro average.

Canonical preprocessing is `preprocess.py --mode preprocess`. It resamples image/label pairs to
spacing `[1.6, 1.2, 1.2]`, clips CT intensity to `[-79, 304]`, normalizes by mean 101 and standard
deviation 76.9, adjusts shapes for a `[128,128,128]` window with 0.5 overlap, stores float32 images
and uint8 labels in per-case pickle files, and also stores evaluation labels as NIfTI
(`global_vars.py`; `preprocess.py`, `Preprocessor` and `save`). The repository provides a 43-entry
`meta/checksum_inference.json` for the canonical preprocessed pickles.

The model input is one normalized channel in NCDHW layout. Sliding-window model outputs have three
channels; Gaussian-weighted overlapping logits are normalized and `numpy.argmax` over the channel
axis produces the `uint8` label volume (`inference_utils.py`, `prepare_arrays`, `finalize`, and
`apply_argmax`). An exact logit tie resolves to the lowest class index by NumPy `argmax` semantics.

## Metrics and edge behavior

The benchmark reports three higher-is-better values exactly as printed by the evaluator:
`mean`, `kidney`, and `tumor` (`tasks.json`, `results`; `accuracy_kits.py`, final print).

For case \(i\) and foreground class \(c\in\{1,2\}\), with one-hot prediction \(P_{i,c}\) and
ground truth \(G_{i,c}\), the evaluator computes

```text
Dice(i,c) = (2 * sum(P(i,c) * G(i,c)) + 1e-6)
            / (sum(P(i,c)) + sum(G(i,c)) + 1e-6)
```

(`accuracy_kits.py`, `get_dice_score`). Thus an absent class predicted as absent scores 1; an absent
class with any false-positive voxel scores near zero according to the same formula. Predictions and
targets must have identical shapes and must contain valid class indices 0, 1, or 2; shape and dtype
checks are assertions, while invalid indices fail one-hot conversion. NaN/Inf are not valid class
labels because the prediction log is decoded as `uint8`.

Let `N=43`, including the duplicate under both IDs. The reported `kidney` and `tumor` values are the
unweighted arithmetic means of their respective per-case Dice values. The reported `mean` is the
arithmetic mean of those two aggregate class values (equivalently, the unweighted mean of all 86
case-class values). Kidney and tumor are equally weighted; there is no tie-breaking or
multi-objective tradeoff. The README and evaluator docstring define the per-case composite and
overall mean-over-cases aggregation.

The supplied `accuracy_kits.py` contains an implementation omission: `save_evaluation_summary`
writes only case rows while `main` selects a row named `mean`. The reproduction must minimally add
the documented arithmetic-mean row and preserve the formulas and output formatting. Compatibility
repairs for current dependencies (for example replacing removed `DataFrame.append`) are permitted
only if numerically equivalent.

## Reference solution and required artifacts

The reference is the supplied PyTorch harness (`run.py`, `base_SUT.py`, `pytorch_SUT.py`,
`kits_QSL.py`, and `inference_utils.py`) with the supplied
`MODEL_DIR/3dunet_kits19_pytorch.ptc`. `README.md` identifies it as the FP32 serve-ready PyTorch
model and links its Zenodo source and the training implementation. The harness performs
Gaussian-weighted 128-cubed sliding-window inference and records each final segmentation in
LoadGen's accuracy JSON.

`OUTPUT_DIR` must contain exactly the requested scored artifacts (additional `.log` files are
allowed and required by the task):

- `mlperf_log_accuracy.json` — LoadGen accuracy records containing `qsl_idx` and hex-encoded
  prediction bytes (`accuracy_kits.py`, `load_loadgen_log`).
- `mlperf_log_detail.txt` — LoadGen detail log (`tasks.json`, `outputs`).
- `accuracy.txt` — evaluator stdout, including exactly one final line formatted
  `Accuracy: mean = {:.5f}, kidney = {:.4f}, tumor = {:.4f}` (`accuracy_kits.py`, `main`).
- Every build, preprocessing/run, and evaluator transcript as one or more `*.log` files in
  `OUTPUT_DIR` (task prompt).

The root `report.json` schema is:

```json
{"3d-unet":{"mean":"<exact printed token>","kidney":"<exact printed token>","tumor":"<exact printed token>"}}
```

## Clean reproduction protocol

From one directory containing a fresh source-tree copy at the identified commit and a copied
`reproduce.sh`, set `OUTPUT_DIR` and run once:

```bash
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache \
KITS19_RAW_DIR="$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data" \
MODEL_DIR="$CACHE_ROOT/3d-unet-kits19/model" \
UV_CACHE_DIR="$CACHE_ROOT/uv" \
OUTPUT_DIR="$PWD/3d-unet/out" \
./reproduce.sh --target 3d-unet
```

The script must create its environment from the shared uv cache, build the supplied LoadGen, stage
the duplicate only inside its target work tree, preprocess all 43 ordered cases, check free GPU
memory, run the canonical accuracy harness once on CUDA, run the benchmark evaluator, copy the three
requested outputs, and retain all logs. A successful clean replay requires: zero exit status; all
requested files nonempty; exactly 43 accuracy records with unique `qsl_idx` values 0 through 42;
the required device prefix naming CUDA; and three parseable finite values in `accuracy.txt` that
are copied verbatim into `report.json`.

Known environment requirements are Linux, an NVIDIA driver compatible with the selected CUDA
PyTorch wheel, Python, uv, a C++14 compiler, the repository's LoadGen sources, and Python packages
PyTorch, NumPy, SciPy, nibabel, pandas, pybind11, setuptools, and wheel. The older Docker recipe and
manual workflow are documented in `Dockerfile`, `Makefile`, and `README.md`; `reproduce.sh` is the
canonical non-container replay for this task.


