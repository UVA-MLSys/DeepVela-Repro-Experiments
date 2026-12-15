# Dataset

This folder has two sides, plus an index of the paper's runs. `tasks/` holds what defines a reproduction task, which is what an agent is given and how its run is scored. `results/` holds what agents produced and the records used to analyze it.

```text
tasks/
  records/          task records: the benchmark repository, pinned commit, inputs, compute and time cap.
                    Task prompts are rendered from these (format: docs/dataset-schema.md)
  input_specs/      download sources and checksums of raw inputs (BERT and 3D U-Net only)
  bundles/          ready-to-run tasks: prompt, benchmark source, rubrics
    mlperf/         11 MLPerf Inference tasks, unmasked (C0)
    mlperf-c0-c6/   BERT and 3D U-Net under masking conditions C0 to C6
results/
  mlperf/           the first trial of each workflow on the 11 C0 tasks
  mlperf-c0-c6/     the masking study's runs
  failure_taxonomy/ labels for failed tool calls in run ledgers
paper_runs.json     every MLPerf run reported in the paper, by task, workflow and trial: its original
                    folder on our cluster and, where one is included here, its copy under results/
```

**Where to start:**

- To profile an MLPerf benchmark from a finished reproduction, read [`results/mlperf/`](results/mlperf/README.md). It links to the [task README](tasks/bundles/mlperf/README.md), which lists the inputs to download.
- To run an agent on a task, read the bundle's README under [`tasks/bundles/`](tasks/bundles/).

Bundles and results contain reference answers: rubric targets and reported results. Do not let an agent being evaluated read either.

`tasks/records/` also has records for other benchmarks, such as HeCBench, LAMMPS and ClimateLearn. They have no bundles or results yet.
