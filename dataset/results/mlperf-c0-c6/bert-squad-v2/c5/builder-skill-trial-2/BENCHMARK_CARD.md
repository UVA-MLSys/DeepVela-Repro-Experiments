# BERT-Large SQuAD v1.1 Offline Accuracy Benchmark

## Status and provenance

This card is the executable contract for target `bert-squad` in `tasks.json`. The source tree is
the supplied, Git-metadata-free snapshot of commit `3fbc329939999c13d0a7b5e67fb2092287e06047`.
The only external inputs permitted are the read-only cache paths below. A read-only prior trial was
used only after its files matched the hashes in `prior-artifacts/provenance.json`; current input
hashes were checked independently. No prohibited results repository or results table was consulted.

- Scientific motif: **Computational Science & AI**.
- Primary AI/ML motif: **Reasoning & Generalization** (extractive question answering).
- Computing motif: **Throughput Bound** (LoadGen Offline), though this target scores accuracy.

Sources: `tasks.json`; `prior-artifacts/provenance.json`; `repo/language/bert/README.md` (title,
Supported Models, Details); `repo/language/bert/run.py` (`scenario_map`, accuracy mode).

## 1. Problem and constraints

Run BERT-Large in fp32 with the PyTorch backend on every tokenized feature generated from the
SQuAD v1.1 development set. Each feature supplies `input_ids`, `input_mask`, and `segment_ids` of
at most 384 positions; the model emits start and end logits. Post-processing selects an answer
span and the evaluator compares its text with all annotated answers for that question.

Canonical clean command:

```bash
OUTPUT_DIR="$PWD/bert-squad/out" ./reproduce.sh --target bert-squad
```

The underlying command is `python3 run.py --backend=pytorch --accuracy`; omitted `--scenario`
means `Offline`. The run must use this machine's NVIDIA A100 80GB directly, never Slurm, and check
free GPU memory immediately before execution. Only one reproduction GPU run may execute at once,
and its batch size must fit observed free memory. Inputs are read-only; persistent files remain in
the workspace.

Sources: `tasks.json`; task specification; `repo/language/bert/run.py` (`get_args`, `main`);
`repo/language/bert/README.md` (Details); `repo/language/bert/squad_QSL.py` constants.

## 2. Dataset and schema

The sole evaluation dataset is
`$CACHE_ROOT/bert-squad/data/dev-v1.1.json`, with
`CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache`. It is SQuAD version 1.1 JSON:
top-level `version` and `data`; each article has `title` and `paragraphs`; each paragraph has
`context` and `qas`; each QA has string `id`, `question`, and `answers`; each answer has `text` and
integer `answer_start`. The file has 48 articles, 2,067 paragraphs, and 10,570 uniquely addressed
questions. Its size is 4,854,279 bytes and SHA-256 is
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.

This benchmark is evaluation-only: the complete SQuAD v1.1 development set is the canonical
validation split; no training/test split is consumed. No augmentation, enrichment, filtering, or
subset is allowed. Conversion uses uncased WordPiece tokenization, `max_seq_length=384`,
`max_query_length=64`, and `doc_stride=128`. Multiple features may map to one QA identifier.

Sources: supplied dataset inspected locally; `repo/language/bert/squad_QSL.py`;
`repo/language/bert/accuracy-squad.py`; `repo/language/bert/evaluate_v1.1.py`.

## 3. Model and software inputs

Read-only model inputs are `$MODEL_DIR/model.pytorch` and `$MODEL_DIR/vocab.txt`, where
`MODEL_DIR=$CACHE_ROOT/bert-squad/model`:

- `model.pytorch`: 1,340,665,723 bytes, SHA-256
  `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`.
- `vocab.txt`: 231,508 bytes, SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.

The BERT-Large architecture has 24 transformer layers, hidden size 1024, intermediate size 4096,
16 attention heads, vocabulary size 30,522, and maximum position count 512. The separately staged
`$DEEPLEARNING_EXAMPLES_DIR` is NVIDIA DeepLearningExamples commit
`729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`; its
`PyTorch/LanguageModeling/BERT` modules supply model/tokenization code. Package resolution must use
only `UV_CACHE_DIR=$CACHE_ROOT/uv` and set `UV_EXCLUDE_NEWER=2026-11-10`.

The Dockerfile's historical pins (`torch==1.4.0`, `transformers==2.4.0`, `numpy==1.18.0`,
`tokenization==1.0.7`) are not directly installable on this Python/CUDA host. The reproduction owns
a compatible environment and records its build log. The source snapshot omits the imported
`language/bert/pytorch_SUT.py`; the standalone wrapper must supply equivalent LoadGen/PyTorch glue
without modifying `repo`.

Sources: local input hashes/sizes; `repo/language/bert/bert_config.json`;
`repo/language/bert/Dockerfile`; `repo/language/bert/run.py`; `repo/language/bert/README.md`.

## 4. Metrics

Normalize prediction and truth by lowercasing, removing ASCII punctuation, removing articles
`a`, `an`, and `the`, and collapsing whitespace.

- **Exact match (higher is better):** 1 when normalized strings match, otherwise 0.
- **Token F1 (higher is better):** whitespace-tokenize normalized strings. If `c` is multiset
  intersection size, precision is `c/|prediction|`, recall is `c/|truth|`, and F1 is
  `2pr/(p+r)`; it is 0 when `c=0`.

For multiple truths, take the maximum score. Average over all 10,570 questions and multiply by
100. Missing IDs score zero. The evaluator has no safe empty-dataset case (division by zero), but
this bounded dataset is nonempty. Stable descending sorting breaks answer-span ties by first
retained candidate. Spans that are out of bounds, outside the context map, lack maximum context,
are reversed, or exceed 30 tokens are discarded. With no surviving span, prediction is `empty`.

The benchmark-owned evaluator is `repo/language/bert/accuracy-squad.py`, which decodes the LoadGen
accuracy log and calls `repo/language/bert/evaluate_v1.1.py`. Its final stdout line is JSON:

```json
{"exact_match": 0.0, "f1": 0.0}
```

Report values must be copied exactly as printed, without rounding or numeric reformatting.

Sources: `repo/language/bert/accuracy-squad.py` (`write_predictions`, `load_loadgen_log`, `main`);
`repo/language/bert/evaluate_v1.1.py` (`normalize_answer`, scoring, `evaluate`).

## 5. Required outputs and logs

`OUTPUT_DIR` must contain nonempty `mlperf_log_accuracy.json` (LoadGen accuracy log),
`mlperf_log_detail.txt` (detail log), and `accuracy.txt` (evaluator stdout), plus every build, run,
and evaluator log as `*.log`. At least one log must contain literal prefix `pytorch device: `.
Root `report.json` has exact shape:

```json
{"bert-squad":{"exact_match":"<value exactly as printed>","f1":"<value exactly as printed>"}}
```

Sources: `tasks.json`; task specification.

## 6. Clean replay protocol and acceptance

Only `reproduce.sh` is copied beside a fresh `repo`. With fixed cache inputs and `OUTPUT_DIR` set,
invoke the target once from that directory. The script must build all absent state, not rely on
prior workspace artifacts, reject unknown targets, and never modify inputs or `repo`.

Acceptance requires exit zero; all declared outputs nonempty; build/run/evaluator logs present;
the device prefix present; a complete LoadGen accuracy run over the full feature QSL; and final
parseable finite `exact_match` and `f1` percentages. Measured values—not README historical values—
are the result. The README's historical fp32 F1 of 90.874% is context, not a threshold.

Sources: task specification; `tasks.json`; `repo/language/bert/README.md` (Supported Models).
