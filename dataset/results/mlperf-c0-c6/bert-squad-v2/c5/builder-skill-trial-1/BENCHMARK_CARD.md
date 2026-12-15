# BERT-Large FP32 SQuAD v1.1 Accuracy Benchmark

## Status, classification, and scope

This is the benchmark contract for target `bert-squad` in `tasks.json`. It specifies the
reference reproduction but does not claim it has succeeded yet. The source is the supplied
Git-less snapshot identified by `prompt.md` as commit
`3fbc329939999c13d0a7b5e67fb2092287e06047`; that identity cannot be independently verified from
Git metadata. The scientific motif is **Computational Science & AI**, the primary AI/ML motif is
**Reasoning & Generalization** (extractive question answering), and the computing motif is
**Throughput Bound** (Offline scenario).

Sources: `tasks.json`; `prompt.md`; `repo/language/bert/README.md`.

## 1. Problem specification and constraints

Given a question and its Wikipedia context from SQuAD v1.1 validation, predict a contiguous
answer span using the supplied BERT-Large uncased FP32 PyTorch model. The canonical command is:

```bash
python3 run.py --backend=pytorch --accuracy
```

It runs the default **Offline** scenario in **AccuracyOnly** mode over the complete validation
set; `--max_examples` is not permitted for the measured run. Features contain `input_ids`,
`input_mask`, and `segment_ids`, with maximum sequence length 384, maximum query length 64, and
document stride 128. The model emits FP32 start and end logits for each token. Post-processing
uses `n_best_size=20` and maximum answer length 30. Tokenization and answer post-processing are
outside the timed path.

The run must execute directly, without Slurm, on this machine's shared NVIDIA A100 80 GB GPU.
GPU free memory must be checked immediately before every GPU run, batch size must fit observed
availability, and GPU work must be serial. Staged inputs are read-only. Persistent files and logs
must remain in this workspace. Package resolution must always use
`UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`. The repositories, mirrors,
published submissions, and results named as prohibited in `prompt.md` must not be accessed.

Sources: `tasks.json` (`task_prompt`, `log_lines`, `hints`); `prompt.md` (platform, access,
cache, and execution constraints); `repo/language/bert/run.py` (`get_args`, `scenario_map`,
`main`); `repo/language/bert/squad_QSL.py` (feature dimensions);
`repo/language/bert/accuracy-squad.py` (`write_predictions`);
`repo/language/bert/README.md` (Details).

## 2. Dataset, schema, provenance, and split

The only evaluation data is `$SQUAD_DIR/dev-v1.1.json`:

```text
SHA-256 95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9
size 4,854,279 bytes; version "1.1"
48 articles; 2,067 paragraphs; 10,570 questions; 10,570 unique question IDs
```

This UTF-8 JSON has top-level `version` and `data`. An article contains `title` and
`paragraphs`; a paragraph contains `context` and `qas`; each QA has unique string `id`,
`question`, and one or more `answers`; an answer has `text` and zero-based character offset
`answer_start`. The question `id` is the evaluation identifier. This benchmark evaluates only
the canonical validation split and performs no training or tuning. Augmentation, enrichment,
omission, alternate splitting, and post-hoc curation are forbidden.

The fixed vocabulary is `$MODEL_DIR/vocab.txt` (SHA-256
`07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`, 231,508 bytes).
`repo/language/bert/create_squad_data.py` and `squad_QSL.py` define preprocessing. A feature cache
may be derived only from these exact data and vocabulary files and stored only under the target
work directory.

Sources: `prompt.md` (input locations and read-only status); inspected staged dataset (hash,
size, version, counts, and schema); `repo/language/bert/create_squad_data.py`;
`repo/language/bert/squad_QSL.py`; `repo/language/bert/README.md`.

## 3. Metrics and evaluator contract

Both metrics are percentages over all 10,570 questions and are higher-is-better:

- **exact_match**: lowercase, remove ASCII punctuation, remove articles `a`, `an`, and `the`,
  and collapse whitespace for prediction and truth. A question scores 1 when the normalized
  prediction equals any normalized ground truth, else 0. The aggregate is
  `100 * sum(question scores) / 10570`.
- **f1**: apply the same normalization, whitespace-tokenize, take the token-multiset
  intersection, and compute precision, recall, and their harmonic mean. No shared token gives
  zero. Use the maximum score across a question's ground truths. The aggregate is
  `100 * sum(question scores) / 10570`.

Maximum-over-truths resolves multiple annotations, so aggregate ties require no additional rule.
A missing prediction emits `Unanswered question ... will receive score 0.` and remains in the
denominator. Invalid spans are discarded during post-processing; if none remain, the prediction
is the literal `empty`. The supplied evaluator would divide by zero on an empty dataset, which is
outside this bounded benchmark. NaN and infinite logits are invalid outputs; no special handling
is defined.

The benchmark-owned evaluation chain is:

```text
mlperf_log_accuracy.json
  -> repo/language/bert/accuracy-squad.py
  -> predictions.json
  -> repo/language/bert/evaluate_v1.1.py
  -> JSON containing exact_match and f1
```

Evaluator stdout must be captured verbatim in `accuracy.txt`, with complete invocation output in
a `*.log` file. `report.json` values must equal the printed JSON numbers exactly, without
rounding or reformatting.

Sources: `repo/language/bert/evaluate_v1.1.py` (`normalize_answer`, score functions, and
`evaluate`); `repo/language/bert/accuracy-squad.py` (`load_loadgen_log`, `write_predictions`,
`main`); `tasks.json` (`results`, `outputs`).

## 4. Reference solution and required artifacts

The reference is the supplied 24-layer, hidden-size 1024, 16-head BERT-Large FP32 PyTorch model:

```text
$MODEL_DIR/model.pytorch
SHA-256 71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f
size 1,340,665,723 bytes
```

Architecture parameters are in `repo/language/bert/bert_config.json`. Modeling code comes from
the separately staged NVIDIA DeepLearningExamples snapshot at commit
`729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`. The README's historical FP32 F1 of 90.874% is
context only and must never be copied as a measured result.

The pinned source lacks `repo/language/bert/pytorch_SUT.py`, although `run.py` imports
`get_pytorch_sut` from it. Therefore the requested command cannot run unmodified. The
reproduction wrapper must visibly supply this missing adapter in its private source copy. It must
load the fixed model unchanged, run CUDA, return evaluator-compatible start/end logits, and print
a line beginning exactly `pytorch device: `.

`$OUTPUT_DIR` must contain nonempty:

```text
mlperf_log_accuracy.json  # LoadGen accuracy log
mlperf_log_detail.txt     # LoadGen detail log
accuracy.txt              # evaluator stdout, including final metric JSON
*.log                     # every build, run, and evaluator log
```

The workspace-root report schema is:

```json
{"bert-squad":{"exact_match":"<printed value>","f1":"<printed value>"}}
```

Sources: staged model inspection; `repo/language/bert/bert_config.json`;
`repo/language/bert/README.md`; `repo/language/bert/run.py`; `tasks.json`; `prompt.md`.

## 5. Clean-environment reproduction protocol

The standalone entry point is:

```bash
OUTPUT_DIR=./bert-squad/out ./reproduce.sh --target bert-squad
```

It must also work when copied alone beside a fresh copy of the supplied repository, with nothing
built and only the fixed absolute inputs available. It must validate the target, build an
isolated environment from the shared uv cache, stage inputs without modifying them, build
LoadGen, preprocess on CPU, check current GPU memory, perform exactly one complete measured
Offline accuracy pass, run the repository evaluator, and copy every required artifact and log to
`OUTPUT_DIR`. The in-session work directory is `./bert-squad/`.

A successful replay requires all named outputs, a run log containing `pytorch device: `, a full
LoadGen accuracy log, and an `accuracy.txt` ending in parseable finite `exact_match` and `f1`
JSON. Logs must record environment/package versions, immutable-input hashes, command lines,
pre-run `nvidia-smi`, exit status, and output hashes. The README's expected F1 is not replay
evidence.

Sources: `prompt.md` (deliverable, clean-copy, logs, cache, compute, and workspace rules);
`tasks.json`; `repo/language/bert/run.py`; `repo/language/bert/accuracy-squad.py`.
