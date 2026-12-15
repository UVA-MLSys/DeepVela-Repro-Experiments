# BERT-Large SQuAD v1.1 Accuracy Benchmark Card

## Scope and evidence

This contract covers target `bert-squad` from `tasks.json:1-3` in the source tree identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`. Claims below cite repository paths and line ranges or the supplied task contract. The scientific motif is **Computational Science & AI**, the primary AI/ML motif is **Reasoning & Generalization**, and no computing motif is assigned because this target evaluates answer quality rather than latency or throughput.

## Problem and constraints

Run BERT-Large fp32 extractive question answering over the full SQuAD v1.1 validation set using the PyTorch backend, MLPerf LoadGen AccuracyOnly mode, and the default Offline scenario. The input to each model invocation is a fixed-length feature containing `input_ids`, `input_mask`, and `segment_ids`; the model emits start and end logits for each token position (`repo/language/bert/README.md:76-81`, `repo/language/bert/pytorch_SUT.py:90-128`). Post-processing selects a text span, and evaluation compares one prediction per question ID with the supplied reference answers (`repo/language/bert/accuracy-squad.py:207-335`, `repo/language/bert/evaluate_v1.1.py:54-84`).

Required execution constraints from the supplied task are:

- run directly, without Slurm, on this machine's shared NVIDIA A100 80GB GPU;
- inspect free GPU memory before every GPU run and run GPU work serially;
- use the fp32 `model.pytorch` and `vocab.txt` in `MODEL_DIR` and `dev-v1.1.json` in `SQUAD_DIR`, without modifying those inputs;
- use only `UV_CACHE_DIR=$CACHE_ROOT/uv` for package caching and set `UV_EXCLUDE_NEWER=2026-11-10` on every `uv` resolution command;
- use the separately staged `DEEPLEARNING_EXAMPLES_DIR` only as the import tree expected by `pytorch_SUT.py` and accuracy post-processing;
- invoke the repository launcher as `python3 run.py --backend=pytorch --accuracy`; Offline is the argument default (`repo/language/bert/run.py:30-47`), and `--accuracy` selects AccuracyOnly mode (`repo/language/bert/run.py:153-162`).

There is no performance acceptance bound in this target. `repo/language/bert/user.conf:1-5` contains scenario performance targets, but AccuracyOnly mode makes them non-objective configuration for this run.

## Dataset and schema

The bounded evaluation dataset is exactly:

`$SQUAD_DIR/dev-v1.1.json`

- SHA-256: `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`
- JSON top-level fields: `version` (must be `"1.1"`) and `data`.
- `data` is an array of 48 articles. Each article has a title and paragraphs; each paragraph has `context` text and `qas`; each QA has `id`, `question`, and one or more `answers`, whose records contain `text` and `answer_start`.
- The supplied file contains 10,570 question records. Question `id` is the evaluator's instance identifier (`repo/language/bert/create_squad_data.py:62-125`, `repo/language/bert/evaluate_v1.1.py:59-76`).

Only the canonical SQuAD v1.1 validation split is in scope; no training or test split is supplied for this task. No augmentation, enrichment, truncation, or `--max_examples` is permitted. Dataset acquisition provenance is documented only indirectly by the repository's download rule and README (`repo/language/bert/Makefile`, target `download_data`; `repo/language/bert/README.md:53-63`). A persistent dataset identifier, license statement, and full split-generation procedure are unknown from the allowed evidence.

The model inputs are derived feature windows. The repository defines their fields (`unique_id`, `example_index`, `doc_span_index`, tokens and mappings, `input_ids`, `input_mask`, and `segment_ids`) at `repo/language/bert/create_squad_data.py:41-59`, but intentionally removes the conversion contract at lines 128-143. Consequently, window length, question truncation, document stride, WordPiece construction, max-context selection, and initial unique ID are absent from the packaged evidence and must be made explicit by the reproduction implementation.

Model input identities:

- `$MODEL_DIR/model.pytorch`, SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`
- `$MODEL_DIR/vocab.txt`, SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`
- Architecture: 24 layers, hidden size 1024, 16 attention heads, intermediate size 4096, maximum position embeddings 512, vocabulary size 30,522 (`repo/language/bert/bert_config.json`).

## Metrics

The benchmark reports two higher-is-better percentages over all 10,570 QA records. Text normalization lowercases, removes ASCII punctuation, removes the English articles `a`, `an`, and `the`, then collapses whitespace (`repo/language/bert/evaluate_v1.1.py:14-32`).

For question \(i\), prediction \(p_i\), and reference answer set \(G_i\):

- **Exact match**: \(100/N \sum_i \max_{g\in G_i} 1[normalize(p_i)=normalize(g)]\).
- **Token F1**: after normalization and whitespace splitting, calculate multiset token overlap \(c\), precision \(c/|p_i|\), recall \(c/|g|\), and harmonic mean \(2PR/(P+R)\); use 0 when overlap is zero. The per-question score is the maximum over reference answers, and reported F1 is 100 times the mean (`repo/language/bert/evaluate_v1.1.py:35-84`).

Missing predictions receive zero while remaining in the denominator (`repo/language/bert/evaluate_v1.1.py:59-73`). Multiple references are ties resolved by maximum score (`repo/language/bert/evaluate_v1.1.py:45-50`). Every validation question has at least one ground truth in the supplied schema, so an empty ground-truth list is invalid. Empty predictions normalize to no tokens and score exact match only against an empty normalized reference; F1 is 0 because overlap is zero. The evaluator does not explicitly reject non-string predictions, duplicate prediction keys, NaN, or infinity; valid submissions must map each question ID to one JSON string. Aggregation is a macro-average over questions, not feature windows.

The benchmark-owned evaluator is `repo/language/bert/evaluate_v1.1.py`; `repo/language/bert/accuracy-squad.py` reconstructs predictions from LoadGen outputs and calls it. The exact values printed by evaluator stdout are the values to place in `report.json` under keys `exact_match` and `f1`.

## Reference solution and outputs

The reference is the repository PyTorch SUT using the supplied BERT-Large fp32 checkpoint. It constructs the architecture, selects CUDA device 0 if available, loads the state dict, performs no-grad inference, and returns concatenated start/end logits (`repo/language/bert/pytorch_SUT.py:39-128`). The source command is documented at `repo/language/bert/README.md:65-81` and selected by `tasks.json:2`.

The packaged source is not complete as supplied: `repo/language/bert/squad_QSL.py:21-45` requires feature records but `pytorch_SUT.py:83` does not pass them, and `repo/language/bert/create_squad_data.py:128-143` makes conversion raise an error. Reproduction therefore requires a local repair that restores a documented feature contract while leaving the read-only inputs unchanged.

For `OUTPUT_DIR`, the required scored files are:

- `mlperf_log_accuracy.json`: LoadGen accuracy log;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout, including the final JSON object;
- all build, run, and evaluator logs as additional `*.log` files.

The run log must contain a line beginning `pytorch device: ` and identify the model parameter device. `report.json` at workspace root must be exactly shaped as `{"bert-squad":{"exact_match":<printed value>,"f1":<printed value>}}`, preserving the values exactly as printed.

## Clean reproduction protocol

With a fresh copy of `repo` beside `reproduce.sh`, set the four supplied input/cache variables and `OUTPUT_DIR`, then run:

```bash
./reproduce.sh --target bert-squad
```

The script must, from one caller directory and with nothing prebuilt: validate target and inputs; build an isolated environment using only the shared uv cache; stage a writable working copy beneath `./bert-squad/`; link or copy the allowed data, model, and DeepLearningExamples inputs without changing their sources; build MLPerf LoadGen; implement the missing feature presentation; check `nvidia-smi` immediately before inference; run the exact launcher command from the BERT directory; run `accuracy-squad.py` against the generated accuracy log; and copy the required artifacts to `OUTPUT_DIR`. A second clean replay is required to establish that the script is standalone and reproducible.

Unknown until reproduction: the package versions compatible with the current host/CUDA stack, the measured metrics, runtime, peak GPU memory, and whether the repaired feature parameters exactly match the checkpoint's intended presentation.
