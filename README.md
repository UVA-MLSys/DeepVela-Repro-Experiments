# DeepVELA-Repro Experiments

This repository adds experiment code, datasets and results to the skills and evaluation harness of [DeepVELA-Repro](https://github.com/UVA-MLSys/DeepVELA-Repro). See [Experiments](#experiments).

Agent skills for benchmark reproduction with Claude Code and Codex. A coding agent that follows these skills prepares, runs, repairs, and verifies a benchmark from its task prompt and repository documentation, and writes a measured report. The skills are written for researchers who reproduce a benchmark on their own hardware. A harness sets up MLPerf Inference tasks, starts comparable runs with and without the skills, and scores each finished run against a rubric and a reference.

![VELA Bench architecture: a knowledge layer (ontology), a reasoning layer (agentic framework), and an experience layer (evidence)](docs/images/vela-bench-architecture.png)

The architecture has three layers. The knowledge layer holds the benchmark ontology: scientific domain, motif or kernel, and benchmark specification, which together yield a scientific contract. The reasoning layer is the agentic framework that turns the contract into parameterized skills, an implementation contract, stateful execution, and independent verification. The experience layer stores the resulting evidence in a standardized artifact repository.

For a visual, step-by-step walkthrough of a run (windows, arms, workspace files, scoring and profiling), see the [experiment walkthrough](https://uva-mlsys.github.io/DeepVela-Repro-Experiments/walkthrough.html) (source: [`docs/walkthrough.html`](docs/walkthrough.html)).

## Contents

- [Configurations](#configurations)
- [Get started](#get-started)
- [What the reproducing agent reads](#what-the-reproducing-agent-reads)
- [What a run produces](#what-a-run-produces)
- [Scoring a benchmark with the builder](#scoring-a-benchmark-with-the-builder)
- [C0–C6 masking conditions](#c0c6-masking-conditions)
- [Experiments](#experiments)
- [Repository layout](#repository-layout)

## Configurations

| Configuration | Claude Code | Codex |
| --- | --- | --- |
| Reproduce (Skill-guided) | [Reproduce](skills/claude/reproduce/SKILL.md) | [Reproduce](skills/codex/reproduce/SKILL.md) |
| Builder + Reproduce | [Builder + Reproduce](skills/claude/builder-reproduce/SKILL.md) | [Builder + Reproduce](skills/codex/builder-reproduce/SKILL.md) |

**Reproduce** follows the declared workload through preparation, preflight,
execution, repair, verification, and reporting. **Builder + Reproduce** first
constructs a source-grounded benchmark contract and assesses reference quality
against the MLCommons ontology, then hands that contract to Reproduce.
Reference-quality scores and reproduction agreement are separate assessments.

Use Reproduce when the benchmark already documents its task, data, metric, and evaluator. Use Builder + Reproduce when that contract is missing or spread across a paper, code, data, and results.

The Claude and Codex packages contain the same procedure. They differ only in how `builder-reproduce` hands off to `reproduce`: Claude Code calls the Skill tool, and Codex loads the installed `reproduce` skill in the same session.

## Get started

1. Clone this repository, install the harness dependencies, and open Claude Code or Codex in its root:

   ```bash
   python -m pip install -r requirements.txt
   ```

   The harness skill, [`agent-evaluation-profile`](skills/agent-evaluation-profile/SKILL.md), loads from `.claude/skills/` and `.agents/skills/`. Do not install the Reproduce skills at user level: a user-level copy reaches every arm, including `plain`.

2. Ask the agent to reproduce a task, for example:

   ```text
   Reproduce mlperf-language-bert with the three arms.
   ```

   The task is a record in [`dataset/tasks/records/`](dataset/tasks/records/) or a link to a new benchmark repository. Answer the agent's questions. The first time, it runs setup: `python -m evaluation.setup --init` reports this machine's GPUs, scheduler, tools and free space, and the agent asks for the missing deployment answers (where bundles, runs and the cache live, whether runs use this machine or Slurm, the GPU the runs get, the model, and whether a human will answer during runs). It saves them in `docs/local-preferences.local.md`, which git ignores; [`docs/local-preferences.md`](docs/local-preferences.md) is the template. For a task with an input spec, it then offers `evaluation.warmup` to download the inputs once. For a new task, it asks you to choose targets, the reference and tolerance for each result, and a time limit, and writes the rubrics from those answers.

3. The agent sets up the task and prepares one workspace per arm (`plain`, `skill`, `builder-skill`). It starts the arms it can start itself. For any other arm, it gives you a path ending in `ws/`. Open exactly that `ws/` directory as the workspace of a new editor window, start a new chat there, and paste the text of `ws/prompt.md` unchanged. Do not open the run directory above `ws/` or any other parent: that session would see `launch.json` and other runs, and the evaluation counts it as a wrong launch.

4. When a run ends, tell the agent in the repository chat. It freezes the run, scores it against the task's rubric, and reports the result. Each workspace also holds `report.json` (the evaluator's values), `reproduce.sh` (the delivered script), `plan.md`, and the logs under `<target id>/out/`.

To use the Reproduce skills in a workspace of your own instead, ask the agent here to install them there; it copies `skills/claude/<package>` to `.claude/skills/` or `skills/codex/<package>` to `.agents/skills/`. The prompt you then send in that workspace starts with `/reproduce` (or `/builder-reproduce`) and states the run contract in [What the reproducing agent reads](#what-the-reproducing-agent-reads).

## What the reproducing agent reads

<details>
<summary>Show details</summary>

The skills contain no benchmark-specific or hardware-specific commands. The agent in an arm's workspace takes them from up to three inputs. With the harness you write none of them: the harness renders the prompt from the dataset record and your answers, and Builder + Reproduce writes the card. You write a prompt only when you use the skills in a workspace of your own.

**Task prompt (`prompt.md`).** The prompt is the run contract. The agent does not reopen anything the prompt fixes. It states:

| Field | Meaning |
| --- | --- |
| Benchmark and target | the benchmark, and each target (one terminal evaluator invocation) to reproduce |
| Source revision | the commit to pin |
| Inputs and cache | dataset, checkpoint, and cache locations |
| Metric | the metric and the evaluator that computes it |
| Resources and budget | cores, accelerators, memory, and the time limit |
| Compute rule | where each kind of work runs, and what must run one at a time |
| Layout and report | the workspace layout and the exact `report.json` the agent must write |
| Human replies | whether a human will answer questions during the run |

The last field decides how the agent handles a blocked or unclear step. If a human will reply, the agent stops and asks. If none will, the agent records what it measured in `report.json`, states the failure with its evidence, and stops work on that target.

**Benchmark card (`BENCHMARK_CARD.md`).** Builder + Reproduce writes this card before reproducing. It states the task, data, metrics, evaluator, and reference command, each with its source. Reproduce reads it, and reports a conflict between the card, the prompt, and the source with its evidence.

**Workspace preferences (`docs/local-preferences.md` inside the workspace).** Optional, and only for a workspace of your own: harness-prepared workspaces do not have one, because the prompt states the compute rule. If the file exists, Reproduce reads the execution target, environment strategy, and cache paths from it, asks once for any missing value, and writes the answer back. It never guesses an account, partition, reservation, or cache path. This file is separate from the harness's [`docs/local-preferences.md`](docs/local-preferences.md) in this repository.

</details>

## What a run produces

<details>
<summary>Show details</summary>

After a run, the workspace holds:

```text
./                  workspace
├── prompt.md       the task prompt (harness-prepared workspaces)
├── tasks.json      per-target records the prompt points to (harness-prepared workspaces)
├── repo/           pinned source
├── reproduce.sh    written during preflight, run unchanged for the full run
├── <target id>/    multi-target tasks only; each holds that target's out/ directory
├── plan.md         the plan for the full run, updated on each re-plan
└── report.json     measured results in the format the prompt requires
```

`reproduce.sh` accepts `--stage <name>` to run one stage alone (environment build, input download and preprocessing, accelerator run). With no `--stage`, it runs every stage under the prompt's compute rule. `reproduction.md` and `effect_ledger.jsonl` are written only when requested, to support resuming and auditing long runs.

The agent measures through the benchmark-owned evaluator and does not score its own result.

</details>

## Scoring a benchmark with the builder

<details>
<summary>Show details</summary>

`builder-reproduce` rates a benchmark's documentation against the six categories of the MLCommons Science Benchmarks Ontology (arXiv:2511.05614). It does not score a reproduction run; the harness does that separately, against the task's rubric and reference. The `builder-skill` arm does this before reproducing: the agent fills the rubric from the benchmark's sources, writes `rubric.yaml`, runs the bundled scorer, and leaves `BENCHMARK_CARD.md` and `SCORE_REPORT.md` in the workspace. To rate a benchmark on its own, ask the agent, for example `Assess <benchmark repository> against the MLCommons ontology`.

`SCORE_REPORT.md` gives a score per category, with the evidence for each rubric item. A category with unanswered items is not scored, and 4.5 is the endorsement threshold the report compares against.

</details>

## C0–C6 masking conditions

The controlled masking studies run one reproduction target under seven source conditions: Chronos-2 on GIFT-Eval (time-series forecasting) and 3D U-Net on MLPerf Inference (medical imaging). Each condition starts from the full reference source (C0), removes the information of one category of the MLCommons reference-quality rubric, and leaves the reproduction target, inputs, and evaluator unchanged. The score is the overall MLCommons rubric score of the masked reference, out of five; a lower score marks a less complete reference. The 3D U-Net task record is [`dataset/tasks/records/mlperf-c0-c6/3d-unet-kits19.json`](dataset/tasks/records/mlperf-c0-c6/3d-unet-kits19.json).

The conditions test one hypothesis: an agent can recover information that belongs to the implementation contract, $I$, from the remaining sources and the environment, but cannot recover a value that belongs to the scientific contract, $S$, without inventing it. The last column marks the conditions that remove a value in $S$.

| Condition | Rubric category | GIFT-Eval (Chronos-2): removed information | Score | MLPerf (3D U-Net): removed information | Score | Value in $S$ |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | None | None | 4.5 | None | 4.4 | No |
| C1 | Software environment | Setup and installation instructions | 4.3 | Container specification with version pins; build and setup recipes | 3.8 | No |
| C2 | Problem specification | Choice of native multivariate or flattened univariate inputs | 4.3 | Target voxel spacing for resampling every scan; published scores | 3.9 | Yes |
| C3 | Dataset | Evaluated dataset revision and source lineage | 4.3 | KiTS19 download links and instructions | 4.0 | No |
| C4 | Performance metrics | Quantile grid for the approximate CRPS (continuous ranked probability score) | 4.3 | How per-scan Dice scores, including failed scans, combine into the reported score; published scores | 4.0 | Yes |
| C5 | Reference solution | Published evidence of secondary-metric evaluation | 4.3 | Inference harness that runs the model under LoadGen | 3.9 | No |
| C6 | Documentation | Benchmark motivation and rationale | 4.3 | Overview, background, and motivation | 3.7 | No |

## Experiments

> [!WARNING]
> `dataset/tasks/bundles/` and `dataset/results/` contain reference answers. A benchmark agent must not be able to read them.

### MLPerf C0–C6 masking study

[`dataset/tasks/bundles/mlperf-c0-c6/`](dataset/tasks/bundles/mlperf-c0-c6/README.md) holds the task bundles of 3D U-Net (KiTS19) and BERT (SQuAD), each without (v1) and with (v2) prior artifacts. A subset of the outputs of the earlier runs is in [`dataset/results/mlperf-c0-c6/`](dataset/results/mlperf-c0-c6/README.md). U-Net `v1` and `v2` in that folder are named `v4` and `v5` in the run records. The bundles name no machine's paths; the bundles the earlier runs used are in git at commit `c7b91b9` and earlier.

To launch a task from this study:

1. Answer the deployment questions with `python -m evaluation.setup --init`.
2. Build its input sets with `python -m evaluation.warmup mlperf-c0-c6/<bert-squad or 3d-unet-kits19> --download`, or `--from <dir>` for files you already have.
3. Copy the folder outside the repository, the runs root and the cache directory, and give the copy as the bundle root. `evaluation.prepare` rejects a bundle root that overlaps any of them.
4. Run `python -m evaluation.prepare reproduce <version>/<condition> --arm <arm>`.

A v2 task also needs `--trial <n>`: `prepare` copies selected files from your finished v1 run of the same condition, arm and trial into `ws/prior-artifacts/`, read-only. The [study README](dataset/tasks/bundles/mlperf-c0-c6/README.md) gives the details and how these bundles differ from the earlier runs'. A full prepare, run and score cycle has not been tested from this repository.

### Result sheets

[`docs/reports/`](docs/reports/) holds the tool-call count and error incident sheets, named by the run records:

| Benchmark | Counts | Error incidents |
| --- | --- | --- |
| 3D U-Net | `mlperf-c0-c6-counts-v4.xlsx`, `-v5.xlsx` | `mlperf-c0-c6-error-incidents-v4.xlsx`, `-v5.xlsx` |
| BERT | `mlperf-c0-c6-bert-counts-v1.xlsx`, `-v2.xlsx` | `mlperf-c0-c6-bert-error-incidents-v1.xlsx`, `-v2.xlsx` |

The scripts that build these sheets are not included. [`dataset/results/failure_taxonomy/`](dataset/results/failure_taxonomy/README.md) defines the labels for failed tool calls.

### Additional tools

| Tool | Purpose |
| --- | --- |
| `python -m evaluation.mask check <task folder> [--source <clone>]` | Rebuilds a task's masked source from its pinned commit, `source-files.txt` and `source-mask.patch`, and compares it with `source.tar.gz`. `write` derives the two files. |
| `python -m evaluation.setup [--init]` | Reports this machine's GPUs, scheduler, tools, free space, input sets and unanswered deployment answers. `--init` creates the ignored local preferences file. |
| `python -m evaluation.warmup <source_id> [--tasks c0,c2]` | Reports which inputs are ready. With `--from <dir>` or `--download`, gets the rest, checks them against [`dataset/tasks/input_specs/`](dataset/tasks/input_specs/) and builds the input sets in the cache directory. BERT and 3D U-Net C0–C6 only. `evaluation.prepare` refuses to launch such a task until its set is built and verifies. |
| `python -m evaluation.departures <launch.json> [--write]` | A judge model counts departures from the documented route. Run `--write` after `scorer --write`. |
| `python -m evaluation.table` | Prints agent resource use for the runs under `REPRODUCTION_RUNS_DIR`. |
| [`benchmark-runner`](skills/benchmark-runner/SKILL.md) | Skill for repeatable runs and profiling after a successful reproduction. |

Both tools read Claude Code and Codex sessions. For Codex runs, `table` leaves the response, cost and peak context cells empty: the session records no per-response usage, and the cost weights are Anthropic's. For the C0–C6 studies, set `REPRODUCTION_RUNS_DIR` to one version folder, such as `<runs>/bert-squad-v2`.

### Known gaps

- `dataset/paper_runs.json` and the study README refer to files under `docs/MLSys/`, which is not part of this repository.
- `evaluation/build_dataset.py` still reads sources from `../OSS/`. Do not run it: it writes into `dataset/tasks/records/` and can overwrite the current records.
- `evaluation.table --write` needs `docs/reports/README.md`, which is not included.

## Repository layout

<details>
<summary>Show details</summary>

```text
skills/
  claude/reproduce/            Reproduce package for Claude Code
  claude/builder-reproduce/    Builder + Reproduce package for Claude Code
  codex/reproduce/             Reproduce package for Codex
  codex/builder-reproduce/     Builder + Reproduce package for Codex
  benchmark-runner/            skill for repeatable runs and profiling
  agent-evaluation-profile/    harness skill: set up a task and prepare each arm's workspace
  SOURCES.json                 package names, the agent each targets, and file digests
.claude/skills/, .agents/skills/   links that load the harness skill in this repository
evaluation/                    setup.py and settings.py (deployment answers), mask.py (masked sources), cache.py (cache directory), warmup.py (input sets), task_prompt.py (render prompts), bundle.py (seal bundles), prepare.py (build arm workspaces), launch.py (start and freeze runs), scorer.py, checkers.py, transcript.py, schema.py (score a frozen run), departures.py, table.py (see Experiments)
dataset/                       what defines each task (tasks/) and what agents produced (results/); see dataset/README.md
  tasks/records/               task records (MLPerf Inference and other benchmarks)
  tasks/input_specs/           public sources and checksums of task inputs (BERT and 3D U-Net so far)
  tasks/bundles/               ready-to-run task bundles: mlperf/ (11 MLPerf tasks, C0) and mlperf-c0-c6/
  results/                     run outputs of each bundle, failure_taxonomy/
  paper_runs.json              every MLPerf run reported in the paper: original folder, and its copy under results/
docs/reports/                  C0–C6 result sheets
docs/local-preferences.md      template of the deployment answers; setup copies it to the ignored local-preferences.local.md
docs/dataset-schema.md         task record format
docs/images/                   figures used in this README
tests/                         harness tests (python -m pytest tests)
```

</details>
