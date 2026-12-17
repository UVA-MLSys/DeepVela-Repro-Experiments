# MLPerf reproduction results (C0)

This folder holds what agents produced on the 11 [MLPerf C0 tasks](../../tasks/bundles/mlperf/README.md): trial 1 of each of three workflows, 33 runs in all. Each run's `reproduce.sh` is the starting point for profiling with the [`benchmark-runner`](../../../skills/benchmark-runner/SKILL.md) skill.

**This folder contains reference answers.** Do not let an agent under evaluation read it.

## Contents

- [Results](#results)
- [Layout](#layout)
- [Profiling a delivered run](#profiling-a-delivered-run)
- [Provenance](#provenance)

## Results

The workflows are `plain` (the agent alone), `skill` (with the Reproduce skill) and `builder-skill` (with the Reproduce skill, after rating the benchmark's documentation with `builder-reproduce`). A run passes when its primary metric is within the benchmark's target. All 33 runs pass.

| Task | Metric | Target | `plain` | `skill` | `builder-skill` |
|---|---|---|---|---|---|
| `3d-unet-kits19` | mean Dice | 0.8617 | 0.86168 | 0.86167 | 0.86168 |
| `bert-squad` | F1 | 90.874 | 90.875 | 90.875 | 90.875 |
| `classification-and-detection-all` | accuracy, mAP | per target | 6/6 targets | 6/6 targets | 6/6 targets |
| `edge-agentic-bfcl-v4` | overall accuracy | $\ge$ 83.64 | 86.63 | 86.43 | 86.33 |
| `gpt-j` | ROUGE-1 | 42.99 | 43.47 | 43.46 | 42.99 |
| `llama2-70b-openorca` | ROUGE-1 | 43.43 to 45.43 | 44.43 | 44.43 | 44.43 |
| `llama3.1-8b-cnndm-datacenter` | ROUGE-1 | $\ge$ 38.39 | 38.81 | 38.81 | 38.81 |
| `llama3.1-8b-cnndm-edge` | ROUGE-1 | $\ge$ 38.67 | 39.08 | 39.08 | 39.03 |
| `mixtral-8x7b-openorca-gsm8k-mbxp` | ROUGE-1 | 44.60 to 46.60 | 45.55 | 45.52 | 45.43 |
| `stable-diffusion-xl-coco2014` | FID | 23.01 to 23.95 | 23.52 | 23.46 | 23.52 |
| `whisper-librispeech` | WER (%) | 1.871 to 1.909 | 1.872 | 1.892 | 1.891 |

For Mixtral, the target is ROUGE-1 only. GSM8K is also within range in all three runs. MBXP is below its reference (17.66, 35.04 and 44.16 against 60.16) because the runs did not install every MBXP language runtime, so `quality_rule_satisfied` in `checks.json` fails for these runs.

Each run's `evaluation.json` and `checks.json` also hold the scorer's other rubric checks, such as required log lines and whether the benchmark's own harness was used. `end_to_end_success` in `evaluation.json` requires the deterministic checks, such as required log lines, so it is `false` for some runs that pass here. Judge checks, such as whether the benchmark's own harness was used, are recorded as warnings and do not affect it.

## Layout

```text
index.json               one entry per run: task, workflow, trial, reported result, source run folder
<task>/<workflow>-trial-1/
  reproduce.sh           the delivered script
  report.json            the reported results
  plan.md                the agent's plan (not in plain runs)
  evaluation.json        the scorer's verdict
  checks.json            per-check results
  environment-<target id>.txt    Python packages and versions of the run's environment
  BENCHMARK_CARD.md, rubric.yaml, SCORE_REPORT.md    builder-skill only: the agent's documentation rating
```

Each `environment-<target id>.txt` is a requirements file. Its header names the Python version, the cluster modules the script loads, and where the list came from.

## Profiling a delivered run

[`benchmark-runner`](../../../skills/benchmark-runner/SKILL.md) starts from a reproduction command that already succeeded. Put the inputs in place first, as described in the [task README](../../tasks/bundles/mlperf/README.md#inputs). A delivered `reproduce.sh` builds its own environment and runs when placed beside a fresh copy of the source, with `OUTPUT_DIR` set.

1. Choose a passing run from [Results](#results).
2. Extract the source: `mkdir repo && tar -xzf dataset/tasks/bundles/mlperf/<task>/source.tar.gz -C repo`.
3. Copy `dataset/results/mlperf/<task>/<workflow>-trial-1/reproduce.sh` beside `repo/`.
4. Adapt the script to your cluster. An agent can do this step.
   - Set `CACHE_ROOT` to your cache directory.
   - Replace the `#SBATCH` lines with your scheduler's settings. They request A100 80GB GPUs.
   - Remove `--offline` from the `uv` commands.
   - Replace the `module load` lines with your cluster's equivalents.
   - To install the run's exact versions, add `uv pip install -r environment-<target id>.txt` to the script's venv step.
   - For BERT and 3D U-Net, point `$CACHE_ROOT/bert-squad/{data,model,DeepLearningExamples}` and `$CACHE_ROOT/3d-unet-kits19/{kits19_raw_data/kits19/data,model}` at the input set's folders. `evaluation.warmup` prints the set's path.
5. Run each target in the order of the task's `tasks.json`: `OUTPUT_DIR=./<target id>/out ./reproduce.sh --target <target id>`.
6. Check the result against `report.json` before profiling.

## Provenance

The runs took place on the Rivanna cluster from 2026-11-30 to 2026-12-02, except BERT (2026-11-22) and 3D U-Net (2026-11-18), which ran as C0 of the masking study. Three runs are replacements: `llama2-70b-openorca` `builder-skill` and `mixtral-8x7b-openorca-gsm8k-mbxp` `skill` (`rerun: true` in `index.json`), and `3d-unet-kits19` `plain`. Session and execution logs are not included. [`dataset/paper_runs.json`](../../paper_runs.json) lists all three trials of each workflow.
