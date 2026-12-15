# Stable Diffusion XL on COCO-2014 — reproduction benchmark card

## Identity and scope

- **Target ID:** `stable-diffusion-xl`.
- **Source revision:** the supplied `repo/` tree is stated by the task manifest to be commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`, provided without Git metadata
  (`tasks.json`, target entry and user-supplied provenance).
- **Scientific motif:** Computational Science & AI.
- **Primary AI/ML motif:** Generative.
- **Computing motifs:** Memory Bound, Throughput Bound.

This benchmark reproduces the image-generation accuracy of the Stable Diffusion XL 1.0 fp16
checkpoint on a fixed 5,000-caption subset of COCO-2014 validation data. Each caption conditions
one generated 1024 x 1024 RGB image; generated-image Inception features are compared with bundled
reference-image statistics using Frechet Inception Distance (FID). The repository describes this
task and subset in `repo/text_to_image/README.md` under "Supported Models", "Dataset", and "Run the
benchmark". The exact requested target, command, result, and artifacts are in `tasks.json`.

## Problem specification and constraints

**Input.** Exactly the 5,000 rows, in row order, of
`$DATASET_DIR/captions/captions.tsv`, together with the fixed latent tensor in
`$DATASET_DIR/latents/latents.pt`. The loader tokenizes `caption` with both checkpoint tokenizers
and uses the shared latent tensor (`repo/text_to_image/coco.py`, `Coco.__init__`, lines 41-68).

**Transformation.** Generate one image per caption with the local SDXL checkpoint. The reference
backend uses classifier-free guidance 8, 20 Euler diffusion steps, a fixed negative prompt, supplied
latents, and tensor output (`repo/text_to_image/backend_pytorch.py`, `BackendPytorch.__init__`,
`load`, and `predict`, especially lines 375-402). LoadGen must run its `Offline` accuracy scenario
over all 5,000 query samples (`tasks.json`; `repo/text_to_image/main.py`, lines 348-372 and 443-491).

**Required configuration and constraints.** Use one NVIDIA A100 80GB GPU, CUDA, the supplied SDXL
1.0 fp16 checkpoint, `--dtype fp16`, `--device cuda`, `--scenario Offline`, and accuracy mode. Do
not enrich, reorder, augment, or replace the dataset, latents, checkpoint, bundled FID statistics,
or repository evaluator. The full run is a Slurm GPU job; `reproduce.sh` itself must contain the
CPU, memory, wall-time, and `--gres=gpu:a100:1` requests but no account, partition, or reservation.
The platform and scheduling constraints come from the user task; the model precision and scenario
also appear in `tasks.json`.

**Expected raw output.** LoadGen records an RGB `uint8` image payload for each query in
`mlperf_log_accuracy.json`. The evaluator reconstructs every unique payload as shape
`(1024, 1024, 3)` (`repo/text_to_image/tools/accuracy_coco.py`, lines 164-196 and 243-296).

## Dataset contract and schema

The read-only dataset is supplied at
`/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/text_to_image/coco2014`. Inspection on
2026-11-30 found 5,000 validation JPEG files, two 5,001-line TSV files including headers, and both
PyTorch and NumPy latent files. The repository documents a 5,000-image/caption COCO-2014 validation
subset with exactly one caption per image (`repo/text_to_image/README.md`, "Dataset").

`captions/captions.tsv` and `captions/captions_source.tsv` are tab-separated and have these fields:

| Field | Meaning / unit |
|---|---|
| `id` | COCO caption identifier; integer |
| `image_id` | COCO image identifier; integer |
| `caption` | UTF-8 natural-language conditioning text |
| `height`, `width` | reference image dimensions in pixels; integer |
| `file_name` | validation JPEG basename |
| `coco_url` | source image URL |

LoadGen's `qsl_idx` is the zero-based TSV row position, not `id`; the evaluator explicitly assumes
that ordering (`repo/text_to_image/tools/accuracy_coco.py`, module docstring and lines 164-195).
The split is the named 5,000-example COCO-2014 validation subset. No training split is used; the
README separately describes a 500-example training-derived calibration subset, which is outside
this target. The source supplies download/preparation scripts under `repo/text_to_image/tools/`, but
this reproduction must use only the pre-provisioned read-only dataset.

## Metric and evaluator contract

The sole reported result is `FID_SCORE`; lower is better. For 2,048-dimensional Inception pool-3
features, let generated samples have mean/covariance `(mu_g, Sigma_g)` and the bundled reference
statistics have `(mu_r, Sigma_r)`. The evaluator computes

`FID = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2 sqrt(Sigma_r Sigma_g))`.

The implementation, including a `1e-6` diagonal stabilization for a non-finite covariance square
root and rejection of a material complex component, is in
`repo/text_to_image/tools/fid/fid_score.py`, lines 139-197. Reference statistics default to
`repo/text_to_image/tools/val2014.npz`; generated means and sample covariances are calculated by
`repo/text_to_image/tools/accuracy_coco.py`, lines 298-316. The final value is converted with
Python `f"{fid_score}"` and printed inside `Accuracy Results: {...}`; `report.json` must preserve
that exact printed string.

Aggregation is one scalar over the set of unique query indices. Duplicate `qsl_idx` entries are
ignored after their first occurrence. Payload bytes that cannot reshape exactly to 1024 x 1024 x 3
raise an error. Missing queries are not imputed; they change the evaluated sample set. An empty set
cannot produce a valid benchmark value. NaN/Inf or evaluator failure is invalid and must not be
reported as a successful score. Ties are exact equality of the printed scalar; there is no
per-class or multi-objective aggregation. The evaluator also prints `CLIP_SCORE`, but it is not a
target result in `tasks.json` and must not appear in `report.json`.

## Reference solution and reproducible protocol

The reference solution is the supplied `repo/text_to_image/` PyTorch/diffusers backend plus the
supplied `repo/loadgen/` Python extension. Package pins are in
`repo/text_to_image/requirements.txt`; LoadGen build requirements are in
`repo/loadgen/pyproject.toml`. Model loading from `checkpoint_scheduler/` and `checkpoint_pipe/` is
defined in `repo/text_to_image/backend_pytorch.py`, `load`.

The deliverable `reproduce.sh --target stable-diffusion-xl` must, from a fresh repository copy:

1. Resolve its base as `$SLURM_SUBMIT_DIR` under Slurm, otherwise its own directory, and require
   `OUTPUT_DIR`, `CACHE_ROOT`, `DATASET_DIR`, and `MODEL_DIR` at the task-specified locations.
2. Set `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution;
   create a target-local environment without modifying the read-only inputs.
3. Build/install the local LoadGen source and pinned text-to-image dependencies.
4. Work in a target-local copy of `repo/`, symlinking `text_to_image/coco2014` and
   `text_to_image/model` to the read-only inputs.
5. From `text_to_image/`, record a line beginning `torch cuda: ` containing
   `torch.cuda.is_available()` and GPU names, then run:

   ```text
   python3 main.py --dataset coco-1024 --dataset-path coco2014 \
     --profile stable-diffusion-xl-pytorch --accuracy --model-path model/ \
     --dtype fp16 --device cuda --scenario Offline --output "$OUTPUT_DIR"
   ```

6. Run `tools/accuracy_coco.py` on `$OUTPUT_DIR/mlperf_log_accuracy.json`, with the supplied
   captions and bundled statistics, and tee evaluator stdout to `$OUTPUT_DIR/accuracy.txt`.
7. Preserve all build, run, and evaluator logs as `*.log` files in `OUTPUT_DIR`; fail nonzero if
   any required artifact or a finite `FID_SCORE` is absent.

Required output files are exactly the scored artifacts named by `tasks.json`:
`mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt`. Extra `*.log` files are
required operational evidence. A clean replay is successful only when the script exits zero,
these artifacts exist, the run log contains the required `torch cuda: ` prefix, and evaluator
stdout contains one finite `FID_SCORE`.

## Unknowns and exclusions

- No acceptance threshold or expected numeric FID is supplied; this is a measured reproduction.
- Power and latency limits are not part of this accuracy target. Hardware type/count, precision,
  scenario, sample set, and the 10-hour overall session limit are fixed constraints.
- Model training code and training hyperparameters are not present in the supplied source tree;
  the benchmark reproduces inference from the supplied checkpoint, not training.
- Public MLCommons repositories, mirrors, submissions, published result tables, and submission
  results are explicitly out of scope and must not be accessed.

