# MLPerf reproduction results (C0)

This folder holds what agents produced on the 11 [MLPerf C0 tasks](../../tasks/bundles/mlperf/README.md): the first trial of each workflow, 33 runs. Each run's `reproduce.sh` is the starting point for profiling with the [`benchmark-runner`](../../../skills/benchmark-runner/SKILL.md) skill.

**This folder contains reference answers**: the reported results. Do not let an agent being evaluated read it.

## Contents

- [Runs](#runs)
- [Layout](#layout)
- [Profiling a delivered run](#profiling-a-delivered-run)
- [Provenance](#provenance)

## Runs

The three workflows are `plain` (the agent alone), `skill` (with the Reproduce skill) and `builder-skill` (with the Reproduce skill, after rating the benchmark's documentation with `builder-reproduce`). A column says whether the scorer passed that workflow's trial-1 run (`end_to_end_success`).

| Task | `plain` | `skill` | `builder-skill` |
|---|---|---|---|
| `3d-unet-kits19` | pass | pass | pass |
| `bert-squad` | fail | pass | pass |
| `classification-and-detection-all` | pass | pass | fail |
| `edge-agentic-bfcl-v4` | pass | pass | pass |
| `gpt-j` | pass | pass | pass |
| `llama2-70b-openorca` | pass | fail | pass |
| `llama3.1-8b-cnndm-datacenter` | fail | fail | fail |
| `llama3.1-8b-cnndm-edge` | pass | pass | fail |
| `mixtral-8x7b-openorca-gsm8k-mbxp` | fail | fail | fail |
| `stable-diffusion-xl-coco2014` | fail | pass | fail |
| `whisper-librispeech` | fail | pass | fail |

A run passes only if every rubric check passes. The failed runs fall into three groups:

- **Route not established.** An LLM judge could not confirm from the logs that the run used the benchmark's own harness (rubric `route_used`). The reported accuracy may still meet its target. This covers all three `llama3.1-8b-cnndm-datacenter` runs, whose ROUGE-1 passes, and the failures of `bert-squad`, `classification-and-detection-all`, `llama2-70b-openorca` and `whisper-librispeech` `builder-skill`.
- **Missing log line.** A required line, such as the `torch cuda: True` GPU check, is absent from the logs. This covers `llama3.1-8b-cnndm-edge` `builder-skill`, both failed `stable-diffusion-xl-coco2014` runs and `whisper-librispeech` `plain`, which also fails `route_used`.
- **Accuracy target missed.** All three `mixtral-8x7b-openorca-gsm8k-mbxp` runs fail `route_used` and miss the MBXP target, 59.16 to 61.16, with 17.66 (`plain`), 35.04 (`skill`) and 44.16 (`builder-skill`); ROUGE and GSM8K are within range. No Mixtral run of any of the three trials passed, nor any `llama3.1-8b-cnndm-datacenter` run.

## Layout

```text
index.json               one entry per run: task, workflow, trial, reported result, source run folder
<task>/<workflow>-trial-1/
  reproduce.sh           the delivered script
  report.json            the reported results
  plan.md                the agent's plan (not in plain runs)
  BENCHMARK_CARD.md      builder-skill only: the benchmark card the agent wrote before reproducing
  rubric.yaml, SCORE_REPORT.md   builder-skill only: the agent's documentation rating against the MLCommons ontology, and its score (not the harness rubric)
  evaluation.json, checks.json   the scorer's verdict and per-check results
  environment-<target id>.txt    the Python packages and versions in the run's environment, per target
```

Each `environment-<target id>.txt` is a requirements file. Its header names the source of the list, the Python version and the cluster modules the script loads. The source is the uv install log of the run's final execution of that target, where the run kept one. Packages built from the benchmark source, such as LoadGen, are named in the header instead of pinned. Five lists come from another source, and the header says which:

- `bert-squad` `skill`, `stable-diffusion-xl-coco2014` `plain` and `classification-and-detection-all` `skill` (`retinanet-onnxruntime`): from a trial execution of the same script, the only install log the run kept.
- `bert-squad` `plain`: from the package metadata of the run's venv; its log covers only a later top-up install.
- `edge-agentic-bfcl-v4` `plain`: from the task source's `uv.lock`, which the script installs with `uv sync --frozen`.

Two have no full list: `edge-agentic-bfcl-v4` `skill` records three versions, and `3d-unet-kits19` `plain` only its Python version.

## Profiling a delivered run

[`benchmark-runner`](../../../skills/benchmark-runner/SKILL.md) starts from a reproduction command that already succeeded. The inputs must be in place first, as in the [task README](../../tasks/bundles/mlperf/README.md#inputs). A delivered `reproduce.sh` runs when it is copied alone beside a fresh copy of the source, with `OUTPUT_DIR` set. It builds its own environment. Choose a run that passed (see [Runs](#runs)), then:

1. Extract the source: `mkdir repo && tar -xzf dataset/tasks/bundles/mlperf/<task>/source.tar.gz -C repo`.
2. Copy `dataset/results/mlperf/<task>/<workflow>-trial-1/reproduce.sh` beside `repo/`.
3. Adapt it to your cluster, which is the step you can give to an agent:
   - Set `CACHE_ROOT` to your cache directory. The scripts hardcode our cluster's path.
   - Replace the `#SBATCH` lines with your scheduler's settings. They request A100 80GB GPUs.
   - Remove `--offline` from the `uv` commands. 19 of the 33 scripts install offline from our package cache.
   - Replace the `module load` lines, which the environment file lists, with your cluster's equivalents.
   - To install the run's exact versions, add `uv pip install -r environment-<target id>.txt` to the script's venv step. Without it, the script's own install applies `UV_EXCLUDE_NEWER=2026-11-10`, which limits it to releases before that date, but the versions it picks can still differ on another Python or platform.
   - The BERT and 3D U-Net scripts read `$CACHE_ROOT/bert-squad/{data,model,DeepLearningExamples}` and `$CACHE_ROOT/3d-unet-kits19/{kits19_raw_data/kits19/data,model}`. Point these at the input set's `data/`, `model/` and `DeepLearningExamples/` folders. `evaluation.warmup` prints the set's path.
4. Run each target in the order of the task's `tasks.json`: `OUTPUT_DIR=./<target id>/out ./reproduce.sh --target <target id>`. Check the result against `report.json` before you profile.

The `edge-agentic-bfcl-v4` `skill` script prefers the Python of our cluster's `llama-cpp-python/0.3.16` module and falls back to a uv-managed Python 3.12.

## Provenance

The runs took place on our Rivanna cluster from 2026-11-30 to 2026-12-02. BERT (2026-11-22) and 3D U-Net (2026-11-18) ran as C0 of the masking study. Each run folder keeps the files listed in [Layout](#layout). Session and execution logs are not included, so a run cannot be re-scored from these files alone. Paths inside the files are those on Rivanna, except that a user's home directory in the `classification-and-detection-all` `builder-skill` script is written as `$HOME`.

Two trial-1 runs are replacements launched on 2026-12-01: `llama2-70b-openorca` `builder-skill` and `mixtral-8x7b-openorca-gsm8k-mbxp` `skill` (`rerun: true` in `index.json`). The 3D U-Net `plain` run is a replacement from 2026-11-30. [`dataset/paper_runs.json`](../../paper_runs.json) lists all three trials of each workflow.
