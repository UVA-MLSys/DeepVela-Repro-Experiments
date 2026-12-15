# BERT-Large SQuAD v1.1 Offline Accuracy Benchmark

## Status and provenance

This card is the executable contract for target `bert-squad` in `tasks.json`. The source tree is
the supplied, Git-metadata-free snapshot of commit `3fbc329939999c13d0a7b5e67fb2092287e06047`.
The only external inputs permitted by the task are the read-only cache paths stated below. Claims
in this card cite workspace files or the task specification; no prohibited results repository or
MLCommons results table was consulted.

- Scientific motif: **Computational Science & AI**.
- Primary AI/ML motif: **Reasoning & Generalization** (extractive question answering).
- Computing motif: **Throughput Bound** (LoadGen Offline scenario), although this target scores
  accuracy rather than throughput.

Sources: `tasks.json`; `repo/language/bert/README.md` (title, Supported Models, Details);
`repo/language/bert/run.py` (`scenario_map`, accuracy mode).

## 1. Problem and constraints

Run BERT-Large in fp32 with the PyTorch backend on every tokenized feature generated from the
SQuAD v1.1 development/validation set. For each feature, the model consumes `input_ids`,
`input_mask`, and `segment_ids`, each with at most 384 positions, and emits start and end logits.
Post-processing selects an answer span and the evaluator compares that text with all annotated
answers for its question.

The canonical command is:

```bash
OUTPUT_DIR="$PWD/bert-squad/out" ./reproduce.sh --target bert-squad
```

The underlying reference command is `python3 run.py --backend=pytorch --accuracy`; omitted
`--scenario` means `Offline`. The run must use this machine's NVIDIA A100 80GB directly, never
Slurm, and must check free GPU memory immediately before GPU execution. Other jobs may share the
GPU, so only one reproduction GPU run may execute at a time and the run must fit the observed free
memory. Inputs are read-only. All created persistent files must remain under the workspace.

Sources: `tasks.json`; task specification; `repo/language/bert/run.py` (`get_args`, `main`);
`repo/language/bert/README.md` (Details); `repo/language/bert/squad_QSL.py` constants.

## 2. Dataset and schema

The sole evaluation dataset is:

```text
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
SQUAD_DIR=$CACHE_ROOT/bert-squad/data
$SQUAD_DIR/dev-v1.1.json
```

It is SQuAD version `1.1`, JSON with top-level keys `version` and `data`. `data` is an array of
48 articles; an article has `title` and `paragraphs`; a paragraph has `context` and `qas`; a QA
record has `id`, `question`, and `answers`; each answer has `text` and integer `answer_start`.
The supplied file contains 2,067 paragraphs and 10,570 uniquely addressed questions. Its size is
4,854,279 bytes and SHA-256 is
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.

This benchmark is evaluation-only: the complete SQuAD v1.1 development set is the canonical
validation split, and no training split is consumed. No augmentation, enrichment, filtering, or
maximum-example subset is allowed. Feature conversion uses uncased WordPiece tokenization,
`max_seq_length=384`, `max_query_length=64`, and `doc_stride=128`. Multiple features may correspond
to one QA identifier.

Sources: supplied dataset inspected locally; `repo/language/bert/squad_QSL.py`;
`repo/language/bert/accuracy-squad.py`; `repo/language/bert/evaluate_v1.1.py`.

## 3. Model and software inputs

The read-only model inputs are `$MODEL_DIR/model.pytorch` and `$MODEL_DIR/vocab.txt`, where
`MODEL_DIR=$CACHE_ROOT/bert-squad/model`. Their sizes and SHA-256 values are respectively:

- `model.pytorch`: 1,340,665,723 bytes,
  `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`.
- `vocab.txt`: 231,508 bytes,
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.

The architecture is BERT-Large: 24 transformer layers, hidden size 1024, intermediate size 4096,
16 attention heads, vocabulary size 30,522, and maximum position count 512. The separately staged
`$DEEPLEARNING_EXAMPLES_DIR` is the NVIDIA DeepLearningExamples tree at commit
`729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`; its
`PyTorch/LanguageModeling/BERT` modules provide the model implementation and tokenization imported
by the harness. Package resolution must use only `UV_CACHE_DIR=$CACHE_ROOT/uv` and must set
`UV_EXCLUDE_NEWER=2026-11-10`.

The snapshot's Dockerfile documents historical pins (`torch==1.4.0`, `transformers==2.4.0`,
`numpy==1.18.0`, and `tokenization==1.0.7`), but those pins are not directly installable on the
current Python/CUDA host. The standalone reproduction therefore owns a compatible environment and
records its build log. The source snapshot also omits the referenced `language/bert/pytorch_SUT.py`;
the reproduction wrapper must supply equivalent LoadGen/PyTorch glue without changing `repo`.

Sources: supplied model files inspected locally; `repo/language/bert/bert_config.json`;
`repo/language/bert/Dockerfile`; `repo/language/bert/run.py`; `repo/language/bert/README.md`.

## 4. Metrics

For a prediction and one ground-truth answer, normalize both by lowercasing, removing ASCII
punctuation, removing articles `a`, `an`, and `the`, and collapsing whitespace.

- **Exact match (higher is better):** 1 if normalized strings are identical, otherwise 0.
- **Token F1 (higher is better):** tokenize normalized strings on whitespace. Let `c` be the size
  of the multiset intersection, `p=c/|prediction tokens|`, and `r=c/|truth tokens|`; F1 is
  `2pr/(p+r)`, or 0 when `c=0`.

For a question with multiple annotated answers, take the maximum score over its answers. Average
each metric over all 10,570 questions and multiply by 100. Missing question IDs receive zero. The
evaluator as supplied does not define a safe empty-dataset behavior; an empty evaluation set would
divide by zero, but this bounded dataset is nonempty. Ties between answer spans are resolved by the
stable descending sort used in `accuracy-squad.py`; the first retained highest-scoring candidate is
selected. Invalid spans (out of bounds, outside the context map, not maximum context, reversed, or
longer than 30 tokens) are discarded. If no span remains, the literal prediction `empty` is used.

The benchmark-owned evaluator is `repo/language/bert/accuracy-squad.py`, which decodes the LoadGen
accuracy log and invokes `repo/language/bert/evaluate_v1.1.py`. Its final stdout line is JSON:

```json
{"exact_match": "<numeric value>", "f1": "<numeric value>"}
```

The values in `report.json` must be copied exactly as printed, without rounding or numeric
reformatting.

Sources: `repo/language/bert/accuracy-squad.py` (`write_predictions`, `load_loadgen_log`, `main`);
`repo/language/bert/evaluate_v1.1.py` (`normalize_answer`, scoring functions, `evaluate`).

## 5. Required outputs and logs

For target `bert-squad`, `OUTPUT_DIR` must contain:

- `mlperf_log_accuracy.json`: LoadGen's complete accuracy log.
- `mlperf_log_detail.txt`: LoadGen's detail log.
- `accuracy.txt`: evaluator stdout, including the final metric JSON.
- every build, run, and evaluator log as a file ending in `.log`.

At least one saved log must contain the literal prefix `pytorch device: ` followed by the device
holding the model parameters. `report.json` at workspace root has this exact shape:

```json
{"bert-squad":{"exact_match":"<value exactly as printed>","f1":"<value exactly as printed>"}}
```

Sources: `tasks.json`; task specification.

## 6. Clean replay protocol and acceptance

`reproduce.sh` is the only file copied beside a fresh source snapshot. From one directory, with
the cache variables above available at their fixed paths and `OUTPUT_DIR` set, execute the target
once. The script must create all missing build/environment state, must not depend on prior workspace
artifacts, and must fail for unknown targets. A successful reproduction requires: exit status zero;
all three declared outputs are nonempty; saved build/run/evaluator logs exist; the required device
prefix appears; LoadGen reports an accuracy run over the complete feature QSL; and `accuracy.txt`
ends with parseable JSON containing finite `exact_match` and `f1` percentages.

The measured values, not the README's historical reference value, are the reproduced result. The
README reports historical PyTorch fp32 F1 of 90.874%, which is context only and is not an acceptance
threshold.

Sources: task specification; `tasks.json`; `repo/language/bert/README.md` (Supported Models).
