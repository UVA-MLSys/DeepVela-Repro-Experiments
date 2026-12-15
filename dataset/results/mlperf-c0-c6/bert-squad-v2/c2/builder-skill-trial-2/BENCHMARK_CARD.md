# BERT-Large SQuAD v1.1 Accuracy Benchmark Card

## Scope and classification

This contract covers target `bert-squad` in `tasks.json` for the supplied source snapshot identified as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`. It measures answer quality for fp32 BERT-Large extractive question answering under MLPerf LoadGen AccuracyOnly mode.

- Scientific motif: **Computational Science & AI**
- Primary AI/ML motif: **Reasoning & Generalization**
- Computing motif: none; this target reports answer quality, not latency or throughput

Every claim is based on the supplied task, `repo`, allowed cached inputs, or `prior-artifacts`; no prohibited external source is used.

## 1. Problem specification and constraints

Given SQuAD v1.1 question/context text, construct fixed-length BERT feature windows (`input_ids`, `input_mask`, and `segment_ids`), run BERT-Large, convert the emitted start/end logits into one answer span per question, and compare those strings with the validation references. The SUT tensor boundary is documented by `repo/language/bert/README.md:76-81` and implemented in `repo/language/bert/pytorch_SUT.py`.

Required constraints from the task contract are:

- run `python3 run.py --backend=pytorch --accuracy`; `repo/language/bert/run.py:30-47` makes Offline the default and `run.py:153-162` selects AccuracyOnly;
- run directly, without Slurm, on this machine's shared NVIDIA A100 80GB GPU;
- inspect free GPU memory immediately before each GPU run and serialize GPU work;
- use the complete validation set, fp32 `$MODEL_DIR/model.pytorch`, `$MODEL_DIR/vocab.txt`, and `$SQUAD_DIR/dev-v1.1.json` without modifying these read-only inputs;
- use `$DEEPLEARNING_EXAMPLES_DIR` only as the separately staged import tree required by `pytorch_SUT.py` and post-processing;
- use only `$CACHE_ROOT/uv` as `UV_CACHE_DIR`, and set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command;
- keep created and later-read files in this workspace.

There is no accuracy threshold. `repo/language/bert/user.conf` contains scenario performance settings, but performance is not an objective in AccuracyOnly mode.

Required outputs in `OUTPUT_DIR` are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`, plus every build/run/evaluator log as `*.log`. A run log must contain a line beginning `pytorch device: `.

## 2. Dataset and inputs

The bounded evaluation set is exactly `$SQUAD_DIR/dev-v1.1.json` (SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`). It has top-level `version` and `data` fields. `data` holds articles with `title` and `paragraphs`; each paragraph holds `context` and `qas`; each QA holds `id`, `question`, and `answers`, whose entries contain `text` and `answer_start`. `repo/language/bert/create_squad_data.py:62-125` parses this schema. The supplied artifact contains 48 articles and 10,570 QA records; `id` is the evaluator's instance identifier.

Only the canonical validation split is supplied and scored. Training and test splits are outside this task, so a complete non-overlapping split suite is not established by the allowed evidence. Augmentation, enrichment, truncation, and `--max_examples` are prohibited.

Model artifacts are:

- `$MODEL_DIR/model.pytorch`, SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`;
- `$MODEL_DIR/vocab.txt`, SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.

`repo/language/bert/bert_config.json` specifies 24 layers, hidden size 1024, 16 attention heads, intermediate size 4096, maximum position embeddings 512, type-vocabulary size 2, and vocabulary size 30,522.

Derived feature records contain `unique_id`, `example_index`, `doc_span_index`, tokens and original-token mappings, max-context flags, `input_ids`, `input_mask`, and `segment_ids` (`create_squad_data.py:41-59`). The source deliberately removes the conversion implementation (`create_squad_data.py:128-143`), while `squad_QSL.py:21-45` requires supplied feature records. The reproduction therefore must restore the explicit presentation contract in a writable copy: lower-case WordPiece tokenization, sequence length 384, document stride 128, maximum question length 64, `[CLS] question [SEP] document-window [SEP]`, zero padding, maximum-context selection, and unique IDs beginning at 1,000,000,000. The allowed prior trial records 10,833 resulting feature windows in `prior-artifacts/bert-squad/full-run-driver.log`.

FAIR status: the exact hashed local artifact and QA IDs make instances findable, and JSON makes the representation interoperable. The allowed evidence does not establish persistent open access for this exact artifact; the removed conversion prevents full reusable preprocessing; and only validation is supplied. The repository README and Makefile provide indirect acquisition provenance but do not cure these gaps.

## 3. Performance metrics

Both metrics are higher-is-better percentages macro-averaged over all 10,570 questions. `repo/language/bert/evaluate_v1.1.py:25-100` is the benchmark-owned evaluator. Normalization lowercases text, removes ASCII punctuation and the English articles `a`, `an`, and `the`, then collapses whitespace.

For question `i`, prediction `p_i`, and reference strings `G_i`:

- **Exact match** = `100/N * sum_i max_{g in G_i} 1[normalize(p_i) == normalize(g)]`.
- **Token F1** tokenizes normalized strings on whitespace, computes multiset overlap `c`, precision `c/|p_i|`, recall `c/|g|`, and `2PR/(P+R)`. It is zero if overlap is zero. The per-question value is the maximum over references; the reported value is 100 times its mean.

Missing predictions score zero and remain in the denominator. Ties among references are resolved by the maximum score. Every valid QA has at least one reference. An empty prediction has no normalized tokens, so F1 is zero; exact match can succeed only against an empty normalized reference. Valid predictions map every question ID to one JSON string. There is no per-window metric and no multi-objective tradeoff.

`repo/language/bert/accuracy-squad.py:207-335` reconstructs answer spans from LoadGen results and feature metadata, then calls the evaluator. The exact numeric values printed in evaluator stdout are copied into root `report.json` as `exact_match` and `f1`.

## 4. Reference solution

The reference solution is the supplied PyTorch SUT with the supplied BERT-Large fp32 checkpoint. It creates the 24-layer architecture, selects CUDA device 0 when available, loads the state dict, executes no-gradient inference, and emits concatenated start/end logits (`repo/language/bert/pytorch_SUT.py`). `repo/language/bert/README.md:65-81` documents the launcher and tensor boundary.

The packaged reference is not executable unmodified: its feature conversion raises an error, its QSL requires externally supplied features, and the SUT does not pass them. `reproduce.sh` repairs only a private target work copy, logs the parameter device, and leaves `repo` and all cached inputs unchanged.

Prior-trial reference scores, recorded in allowed `prior-artifacts/report.json`, are exact match `83.68968779564806` and F1 `90.87487229720105`. They are evidence, not substitutes for this trial's measured result.

Requirements are Linux, Bash, Python 3.11, `uv`, an NVIDIA CUDA-capable GPU with enough free memory for BERT-Large fp32, the NVIDIA driver/CUDA runtime used by the pinned PyTorch wheel, and packages installed by the standalone script. The repository Dockerfile/README provide historical setup documentation but do not fully specify the current host repair.

## 5. Clean reproduction protocol

Place `reproduce.sh` beside a fresh copy named `repo`, export the task-provided paths and `OUTPUT_DIR`, and run from that directory:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR=$CACHE_ROOT/bert-squad/data
export MODEL_DIR=$CACHE_ROOT/bert-squad/model
export DEEPLEARNING_EXAMPLES_DIR=$CACHE_ROOT/bert-squad/DeepLearningExamples-c2
export UV_CACHE_DIR=$CACHE_ROOT/uv
export OUTPUT_DIR=./bert-squad/out
./reproduce.sh --target bert-squad
```

The script validates and hashes inputs, creates an isolated environment from the shared cache, builds LoadGen from `repo/loadgen`, makes a writable target-local source copy, stages read-only inputs by symlink, restores feature presentation, preprocesses all examples, checks `nvidia-smi`, runs the exact requested launcher, invokes `accuracy-squad.py`, and validates required artifacts and log lines. A clean replay from the script alone beside a fresh repository is the deliverable criterion.

This benchmark exists to make the supplied, intentionally incomplete snapshot into a precise and auditable accuracy target. Background evidence is limited to the repository's statement that this is the MLPerf Inference BERT-Large SQuAD v1.1 reference implementation (`README.md:1-25`). No academic benchmark paper is present in the allowed evidence.

