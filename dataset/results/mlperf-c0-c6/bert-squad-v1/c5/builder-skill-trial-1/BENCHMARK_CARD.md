# BERT-Large FP32 SQuAD v1.1 Accuracy Benchmark

## Status and scope

This card is the benchmark contract for target `bert-squad`. It describes the exact
reproduction requested in `tasks.json` and `prompt.md`; it does not claim that the reference
command has succeeded yet. The subsequent reproduction must use the source tree identified by
the prompt as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied here without Git
metadata, plus only the staged inputs listed below. The source commit identity therefore comes
from `prompt.md`, not from an independently verifiable Git object.

Scientific motif: **Computational Science & AI**. Primary AI/ML motif: **Reasoning &
Generalization** (extractive question answering). Computing motif: **Throughput Bound** (MLPerf
Offline scenario).

Sources: `tasks.json` (target object); `prompt.md` (platform, provenance, access, execution, and
deliverable constraints); `repo/language/bert/README.md` (task and implementation description).

## 1. Problem specification and constraints

Given each question and associated Wikipedia context in the SQuAD v1.1 validation set, predict a
contiguous answer span with the supplied BERT-Large uncased FP32 PyTorch question-answering model.
Run LoadGen in its default **Offline** scenario and **AccuracyOnly** mode using exactly:

```bash
python3 run.py --backend=pytorch --accuracy
```

The canonical run covers the complete validation set; `--max_examples` is not allowed. Tokenizing
and detokenizing are outside the timed path. Each model input feature consists of `input_ids`,
`input_mask` (the README calls this `input_make`), and `segment_ids`, with maximum sequence length
384, maximum query length 64, and document stride 128. The model emits FP32 start and end logits
for every token position, concatenated in LoadGen's accuracy log. Post-processing selects the
highest-scoring valid answer span, with `n_best_size=20` and maximum answer length 30.

The run is constrained to this machine's shared NVIDIA A100-SXM4 80 GB GPU, directly and without
Slurm. Free GPU memory must be checked immediately before the single GPU run, and the run must be
sized to the observed availability. GPU work is serial. The model precision is FP32. The staged
inputs are read-only. All persistent work and logs must stay below the workspace. Package
resolution must set `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`; no other
package cache may be used. Access to the repositories and results explicitly prohibited in
`prompt.md` is out of scope.

Sources: `tasks.json` (`task_prompt`, `log_lines`, `hints`);
`repo/language/bert/run.py` (`get_args`, `scenario_map`, and `main`);
`repo/language/bert/squad_QSL.py` (`max_seq_length`, `max_query_length`, `doc_stride`);
`repo/language/bert/accuracy-squad.py` (`write_predictions`, `load_loadgen_log`, and `main`);
`repo/language/bert/README.md` (Details); `prompt.md` (Compute and Inputs).

## 2. Dataset, schema, provenance, and split

The sole evaluation dataset is the supplied SQuAD v1.1 validation file:

```text
$SQUAD_DIR/dev-v1.1.json
SHA-256 95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9
size 4,854,279 bytes
version field "1.1"
48 articles; 2,067 paragraphs; 10,570 questions; 10,570 unique question IDs
```

It is UTF-8 JSON with top-level `version` and `data`. Each `data` item is an article containing
paragraphs; each paragraph contains `context` and `qas`; each question has `id`, `question`, and
one or more `answers`; each answer has `text` and zero-based character offset `answer_start`.
Question `id` is the unique evaluation identifier. The benchmark uses this canonical validation
split only and does not train or tune. Augmentation, enrichment, sample omission, alternate
splits, and post-hoc curation are forbidden.

The vocabulary is `$MODEL_DIR/vocab.txt` (SHA-256
`07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`, 231,508 bytes).
`create_squad_data.py` and `squad_QSL.py` define conversion into model features. The validation
features may be cached only inside the target work directory and must be derived from these exact
dataset and vocabulary files.

Sources: `prompt.md` (input locations and read-only status); inspected supplied file
`$SQUAD_DIR/dev-v1.1.json` (hash, counts, and schema); `repo/language/bert/create_squad_data.py`;
`repo/language/bert/squad_QSL.py`; `repo/language/bert/README.md` (Supported Models and Details).

## 3. Metrics and evaluator contract

The benchmark reports two percentages, both higher-is-better, over all 10,570 questions:

- **exact_match**: normalize prediction and each ground-truth answer by lowercasing, removing
  ASCII punctuation, removing the articles `a`, `an`, and `the`, and collapsing whitespace.
  A question scores 1 if the normalized prediction exactly equals any normalized ground truth,
  otherwise 0. Report `100 * sum(question scores) / 10570`.
- **f1**: apply the same normalization, split on whitespace, form the multiset intersection of
  prediction and ground-truth tokens, and compute token precision, recall, and their harmonic
  mean. If there are no common tokens, score 0. For multiple ground truths, use the maximum F1.
  Report `100 * sum(question scores) / 10570`.

There are no ties to resolve in metric aggregation: the evaluator takes the maximum over valid
ground truths. A missing prediction prints an `Unanswered question ... will receive score 0.`
diagnostic and contributes zero while remaining in the denominator. Invalid answer spans are
discarded during post-processing; if no valid span remains, the literal prediction `empty` is
used. The evaluator has no defined behavior for an entirely empty dataset (division by zero), but
that edge case cannot occur for the bounded input above. NaN or infinite logits are not valid
benchmark outputs; the repository does not define special handling for them.

The benchmark-owned evaluation chain is:

```text
mlperf_log_accuracy.json
  -> repo/language/bert/accuracy-squad.py
  -> predictions.json
  -> repo/language/bert/evaluate_v1.1.py
  -> one JSON line containing exact_match and f1
```

The exact evaluator stdout must be captured in `accuracy.txt` and its complete invocation output
in a `*.log` file. Values in `report.json` must match the JSON numbers printed by
`evaluate_v1.1.py` exactly, without re-rounding or reformatting.

Sources: `repo/language/bert/evaluate_v1.1.py` (`normalize_answer`, `f1_score`,
`exact_match_score`, `metric_max_over_ground_truths`, and `evaluate`);
`repo/language/bert/accuracy-squad.py` (`write_predictions` and `main`); `tasks.json` (`results`
and `outputs`).

## 4. Reference solution and expected artifacts

The reference solution is the supplied BERT-Large uncased, 24-layer, hidden-size 1024,
16-attention-head FP32 PyTorch model:

```text
$MODEL_DIR/model.pytorch
SHA-256 71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f
size 1,340,665,723 bytes
```

Architecture hyperparameters are in `repo/language/bert/bert_config.json`. The separately staged
NVIDIA DeepLearningExamples tree is fixed at commit
`729963dd47e7c8bd462ad10bfac7a7b0b604e6dd` and supplies PyTorch BERT modeling code. The
repository README documents a historical expected FP32 F1 of 90.874%, but that is contextual
reference information, not a value to copy into `report.json`; only the measured evaluator output
is reportable.

The pinned source tree currently lacks `repo/language/bert/pytorch_SUT.py`, although `run.py`
imports `get_pytorch_sut` from it. Consequently the documented command is not runnable from this
tree without a reproduction wrapper supplying that missing adapter. This is a repairable
implementation gap and must be visible in build logs. The adapter must perform the same bounded
task, print a line beginning `pytorch device: `, load the supplied model without changing it, and
return start/end logits in the layout consumed by the repository evaluator.

For target `bert-squad`, `$OUTPUT_DIR` must contain:

```text
mlperf_log_accuracy.json  # LoadGen accuracy log
mlperf_log_detail.txt     # LoadGen detail log
accuracy.txt              # evaluator stdout, including its final metric JSON line
*.log                     # every build, run, and evaluator log
```

No other file substitutes for a required output. `report.json` at workspace root must have this
shape, with values copied exactly from evaluator output:

```json
{"bert-squad":{"exact_match":"<measured JSON number>","f1":"<measured JSON number>"}}
```

Sources: inspected staged model and vocabulary (hashes and sizes);
`repo/language/bert/bert_config.json`; `repo/language/bert/README.md` (Supported Models);
`repo/language/bert/run.py` (PyTorch import); `tasks.json` (required log prefix, results, outputs);
`prompt.md` (staged DeepLearningExamples commit and reporting contract).

## 5. Clean-environment reproduction protocol

The deliverable is the standalone workspace-root command:

```bash
OUTPUT_DIR=./bert-squad/out ./reproduce.sh --target bert-squad
```

It must also work when `reproduce.sh` alone is copied beside a fresh copy of the supplied source
tree, with none of its build products present and with the fixed absolute cache inputs available.
It must reject unknown or missing target IDs, create only workspace-local persistent files, build
an isolated environment using the shared uv cache, stage (copy or link without modification) the
dataset, model, vocabulary, and DeepLearningExamples input, build LoadGen, check GPU free memory,
run exactly one complete Offline accuracy pass, invoke the repository evaluator, and place the
three named outputs plus all build/run/evaluator `*.log` files in `$OUTPUT_DIR`.

For the requested in-session run, work in `./bert-squad/` and set
`OUTPUT_DIR=./bert-squad/out`. A successful replay requires all three named outputs to be nonempty,
the run log to contain `pytorch device: `, the accuracy log to cover the full LoadGen accuracy
pass, and `accuracy.txt` to end with parseable JSON containing finite `exact_match` and `f1`.
Record toolchain/package versions, the `nvidia-smi` preflight, hashes of immutable inputs, command
lines, exit statuses, and output hashes in logs. Do not treat the README's published reference F1
as replay evidence.

Sources: `prompt.md` (deliverable, clean-copy, ordering, logging, cache, compute, and workspace
requirements); `tasks.json` (target command and validation fields); `repo/language/bert/run.py`
(log location and evaluator invocation); `repo/language/bert/accuracy-squad.py` (evaluator CLI).

