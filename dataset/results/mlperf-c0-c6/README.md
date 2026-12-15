# MLPerf C0–C6 masking study results

This folder holds a subset of the outputs of the earlier runs of the [C0–C6 masking study](../../tasks/bundles/mlperf-c0-c6/README.md): 3D U-Net (KiTS19) and BERT (SQuAD), each in v1 and v2, with 63 runs per version.

**This folder contains reference answers**: the reported results. Do not let an agent being evaluated read it.

## Layout

```text
<version>/
  index.json                  one entry per run: condition, workflow, trial, reported result, source run folder
  <condition>/<workflow>-trial-<n>/
                              reproduce.sh, report.json, evaluation.json, checks.json, plan.md,
                              BENCHMARK_CARD.md, rubric.yaml, SCORE_REPORT.md
```

Each run folder keeps the delivered script, report, scoring files and plan. `plain` runs have no `plan.md`. `builder-skill` runs also keep the benchmark card the agent wrote before reproducing, and its documentation rating against the MLCommons ontology (`rubric.yaml`, scored in `SCORE_REPORT.md`; not the harness rubric). Session logs, execution logs, evaluator logs and the rest of each `prior-artifacts/` folder are not included, so the runs may not be re-scorable from these files alone.

## Provenance

- 3D U-Net task ids were renamed (v4 to v1, v5 to v2) in their scoring outputs. Absolute paths to the original run folders keep the original names.
- `plan.md`, `report.json`, `BENCHMARK_CARD.md`, `rubric.yaml` and `SCORE_REPORT.md` are unchanged from the runs. `reproduce.sh` is too, except that a user's home directory, which 32 scripts use for a uv-managed Python 3.11, is written as `$HOME`.
- `evaluation.json` records the digest of the bundle the run used, which is in git at commit `c7b91b9`, not the digest of the current bundles.

`3d-unet-kits19-v1` C0 `plain` trial 1 is a later replacement run (2026-11-30), requested although no harness fault was found in the original (`plain-2026-11-18-18-52-21`). The matching v2 run received the original run's folder as its prior artifacts, not the replacement's.
