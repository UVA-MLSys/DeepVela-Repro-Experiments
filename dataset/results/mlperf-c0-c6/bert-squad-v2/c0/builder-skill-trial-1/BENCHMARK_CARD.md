# BERT-Large fp32 SQuAD v1.1 Offline Accuracy

This benchmark reproduces extractive question-answering accuracy for the pinned BERT-Large fp32 PyTorch checkpoint on the complete SQuAD v1.1 validation set. The reference path is LoadGen inference, span post-processing, and the checked-in SQuAD evaluator on the specified local NVIDIA A100.

- Scientific motif: Computational Science & AI
- AI/ML motif: Reasoning & Generalization
- Computing motifs: none (accuracy-only)

The contract sources are `tasks.json`, `repo/` (stated source commit `3fbc329939999c13d0a7b5e67fb2092287e06047`; Git metadata is absent), and the immutable paths in the user task. Unknowns are recorded rather than inferred.

## 1. Problem, inputs, outputs, and constraints

Given each SQuAD question and context, construct BERT features, infer start/end token logits with BERT-Large, decode an answer span, and compare it with annotated answers. The required command is `python3 run.py --backend=pytorch --accuracy`; `repo/language/bert/run.py:get_args` defaults to Offline and selects LoadGen AccuracyOnly when `--accuracy` is present.

Immutable inputs are `$SQUAD_DIR/dev-v1.1.json`, `$MODEL_DIR/model.pytorch`, `$MODEL_DIR/vocab.txt`, and `$DEEPLEARNING_EXAMPLES_DIR` at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`. The latter supplies modules imported through the path constructed in `repo/language/bert/pytorch_SUT.py`. `repo/language/bert/squad_QSL.py` fixes lowercase BERT tokenization, maximum sequence length 384, query length 64, and document stride 128. Features contain integer `input_ids`, `input_mask`, and `segment_ids`; the SUT emits paired float32 start/end logits (`pytorch_SUT.py:process_sample`).

`OUTPUT_DIR` must receive:

| File | Meaning |
|---|---|
| `mlperf_log_accuracy.json` | LoadGen records with QSL indices and encoded logits |
| `mlperf_log_detail.txt` | LoadGen detail log |
| `accuracy.txt` | evaluator stdout ending in JSON keys `exact_match` and `f1` |

All build, preprocessing, run, and evaluation logs are retained as `*.log` in `./bert-squad/`. The run log must contain a line beginning `pytorch device: `. Root `report.json` records both numeric values exactly as printed.

Constraints from the task are binding: execute directly (never Slurm) on this machine's shared NVIDIA A100 80GB; inspect free GPU memory immediately before the sole serialized GPU run; do not mutate immutable inputs; use only `UV_CACHE_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv` and `UV_EXCLUDE_NEWER=2026-11-10` for resolution; keep persistent work in this workspace; respect the prohibited repository/result sources; finish within two hours. This is accuracy-only: power, latency, and throughput are neither optimized nor reported.

## 2. Dataset and schema

The supplied JSON declares version `1.1` and contains 48 articles, 2,067 paragraphs, and 10,570 uniquely identified questions (direct inspection of `$SQUAD_DIR/dev-v1.1.json`). The complete supplied validation split is evaluated; training and test splits are absent and their non-overlap is not evidenced.

The hierarchy is `version` plus `data[]`; each article has `title` and `paragraphs[]`; each paragraph has `context` and `qas[]`; each QA has unique string `id`, `question`, and `answers[]`; each answer has `text` and zero-based character offset `answer_start`. `repo/language/bert/create_squad_data.py` constructs windowed features and `squad_QSL.py` configures them. No augmentation, alternate model/vocabulary, omission, `--max_examples`, or alternate post-processing is valid.

The stable per-question IDs and documented JSON schema establish findability and interoperability for this bounded run. Versioned input plus checked-in preprocessing establish reusability of this validation run. Persistent open access, a separate dataset license, and complete canonical train/test splits are not established by the allowed local artifacts.

## 3. Metrics

`repo/language/bert/evaluate_v1.1.py` is the benchmark-owned evaluator. Define `N(s)` by lowercasing, deleting ASCII punctuation, removing articles “a”, “an”, and “the”, collapsing whitespace, then tokenizing on spaces.

- `EM(p,g)=1` iff `N(p)==N(g)`, otherwise 0.
- For token multisets, let `c` be the intersection cardinality. If `c=0`, F1 is 0; otherwise precision is `c/|N(p)|`, recall is `c/|N(g)|`, and F1 is `2PR/(P+R)`.

For each question, each metric takes its maximum over annotated answers. A missing prediction warns and scores zero. A decoded literal `empty` is scored normally. An empty normalized pair has EM 1 but F1 0 under the implementation. Span candidates are deterministically ranked by summed start/end logits and first valid unique text. Each final metric is its per-question sum divided by 10,570 and multiplied by 100. The exact JSON floats printed by the evaluator are authoritative. EM measures strict normalized agreement; F1 captures partial token overlap.

## 4. Reference solution

The reference is `repo/language/bert/pytorch_SUT.py` using the supplied state dictionary and vocabulary. `repo/loadgen/VERSION.txt` identifies LoadGen 6.0.17. `repo/language/bert/bert_config.json` specifies 24 layers, hidden size 1024, intermediate size 4096, 16 heads, 512 positions, vocabulary 30,522, GELU, and dropout 0.1. The SUT loads `BertForQuestionAnswering`, moves it to CUDA when available, switches to evaluation mode, and performs no-gradient inference.

The README documents PyTorch fp32 F1 `90.874%` but not exact match. Canonical values must come from this reproduction, not external tables. The bounded artifacts contain architecture and inference code but do not fully establish the original training hyperparameters and compute.

Requirements are the specified A100, pinned source, staged DeepLearningExamples input, CUDA-capable PyTorch, compatible Transformers/NumPy/Abseil/Six, and a locally built LoadGen extension. `reproduce.sh` owns exact environment construction.

## 5. Reproduction and validity

Beside a fresh `repo/`, set the task's cache/input variables and a writable `OUTPUT_DIR`, then run `./reproduce.sh --target bert-squad`. The script must create everything from scratch, stage dependencies without modifying inputs, build LoadGen, preprocess, record GPU memory, run the required command, evaluate, and copy contracted files. Acceptance requires nonempty outputs, the required device prefix (expected CUDA), full 10,570-question evaluation, and exact report transcription.

A shortened run, CPU fallback, altered immutable input, alternate evaluator, alternate scenario/backend/precision, or externally sourced metric is invalid. The benchmark is motivated by measuring strict and partial correctness of answer-span reasoning while preserving the reference inference/evaluation path. `repo/language/bert/README.md` supplies implementation background, but the bounded artifacts do not establish a preferred academic benchmark citation.
