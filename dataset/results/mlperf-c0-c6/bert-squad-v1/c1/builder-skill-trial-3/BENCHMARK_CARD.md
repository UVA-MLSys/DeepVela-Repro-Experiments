# BERT-Large SQuAD v1.1 PyTorch accuracy benchmark

## Identity and scope

- **Target ID:** `bert-squad` (`tasks.json`, entry `bert-squad`).
- **Pinned source:** the supplied `repo/` tree represents commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047` and intentionally has no Git
  metadata (task prompt).
- **Scientific motif:** Computational Science & AI. **Primary AI/ML motif:**
  Reasoning & Generalization. **Computing motif:** Latency Bound (the reference
  implementation performs single-sample GPU inference, even in Offline mode;
  `repo/language/bert/pytorch_SUT.py`, `issue_queries` and `process_sample`).
- **Purpose:** measure answer quality of the supplied fp32 BERT-Large extractive
  question-answering checkpoint on the canonical SQuAD v1.1 validation set.
  The repository describes this model/task and cites a nominal F1 of 90.874%;
  that number is context, not a pass/fail threshold
  (`repo/language/bert/README.md`, “Supported Models”).

## Problem specification and constraints

For every question/context pair in SQuAD v1.1 validation, tokenize to BERT
features and infer start/end span logits with the supplied BERT-Large
question-answering model. Post-process those logits into one answer string per
question and compare it with all annotated answers (`repo/language/bert/README.md`,
“Details”; `repo/language/bert/accuracy-squad.py`; `repo/language/bert/evaluate_v1.1.py`).

The canonical command is `python3 run.py --backend=pytorch --accuracy`; its
default scenario is Offline and AccuracyOnly mode is selected by `--accuracy`
(`repo/language/bert/run.py`, `get_args` and `main`). Run directly, not through
Slurm, on this machine's NVIDIA A100 80GB GPU. Before each GPU run, record
`nvidia-smi` free memory and do not launch unless the checkpoint/inference fits.
Only one GPU run may be active for this reproduction (task prompt). The source
uses `cuda:0` when CUDA is available and otherwise silently falls back to CPU
(`repo/language/bert/pytorch_SUT.py`, `BERT_PyTorch_SUT.__init__`); this contract
requires the run log to contain `pytorch device: cuda:0`, making actual GPU use
observable. No latency or throughput result is reported by this accuracy-only
target.

## Dataset and schema

The read-only dataset is
`$CACHE_ROOT/bert-squad/data/dev-v1.1.json`, SHA-256
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.
It is JSON with top-level `version` (`"1.1"`) and `data`; every article has
`title` and `paragraphs`; every paragraph has `context` and `qas`; every QA has
unique `id`, `question`, and one or more `answers`, each containing answer
`text` and zero-based `answer_start`. The supplied file has 48 articles and
10,570 questions (direct inspection of the supplied file; schema consumed by
`repo/language/bert/create_squad_data.py` and
`repo/language/bert/evaluate_v1.1.py`).

This target intentionally evaluates the complete canonical validation split;
there is no benchmark training or test split in the supplied inputs, and no
augmentation, enrichment, or `--max_examples` truncation is allowed. Feature
conversion uses max sequence length 384, max question length 64, and document
stride 128 (`repo/language/bert/squad_QSL.py`). Each LoadGen sample is a
tokenized feature (`input_ids`, `input_mask`, `segment_ids`); long contexts can
produce multiple features for one question. Feature indices identify LoadGen
responses; QA `id` identifies final predictions
(`repo/language/bert/squad_QSL.py`; `repo/language/bert/accuracy-squad.py`).

Data access for this reproduction is deliberately the supplied local,
read-only cache path from the task prompt. The repository README and Makefile
document the original SQuAD download source, model source, and preprocessing,
but network retrieval is neither needed nor permitted as a substitute for the
hashed supplied inputs.

## Model and reference solution

- Checkpoint: `$MODEL_DIR/model.pytorch`, SHA-256
  `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`.
- Vocabulary: `$MODEL_DIR/vocab.txt`, SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.
- Architecture: BERT-Large question answering, instantiated from
  `repo/language/bert/bert_config.json` by
  `repo/language/bert/pytorch_SUT.py`. Model provenance and conversion are
  documented in `repo/language/bert/README.md`, “Supported Models” and
  “Details”; the README links the openly available model and upstream training
  implementation.
- Auxiliary source: read-only DeepLearningExamples commit
  `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd` at
  `$DEEPLEARNING_EXAMPLES_DIR`, imported by `pytorch_SUT.py` and the accuracy
  pipeline (task prompt).

The deliverable `reproduce.sh` is the environment/setup wrapper. It may copy
the supplied repository into `./bert-squad/`, stage the three supplied input
trees by symlink, build LoadGen, install dependencies from the shared uv cache,
and apply a minimal runtime patch to print the selected PyTorch device. It must
not modify any supplied read-only input. This wrapper is required because the
pinned repository assumes Git submodules and build-relative downloaded inputs
(`repo/language/bert/Makefile`) and omits the required device log line
(`repo/language/bert/pytorch_SUT.py`).

## Metrics

The benchmark-owned evaluator is the pinned
`repo/language/bert/accuracy-squad.py`, which decodes LoadGen's float32
start/end logits and calls `repo/language/bert/evaluate_v1.1.py`. For each
prediction and reference, normalization lowercases, removes ASCII punctuation,
removes the articles “a”, “an”, and “the”, and collapses whitespace.

- **Exact match:** for question \(i\), 1 if the normalized prediction equals
  any normalized annotated answer, else 0. Report
  `exact_match = 100 * sum_i EM_i / N`.
- **F1:** tokenize normalized prediction/reference on whitespace. For each
  reference, compute multiset token overlap; if overlap is empty F1 is 0,
  otherwise precision = overlap/predicted-token-count, recall =
  overlap/reference-token-count, and F1 is their harmonic mean. Use the maximum
  F1 over annotated answers and report `f1 = 100 * sum_i F1_i / N`.

Both are percentages and higher is better. A missing prediction receives zero.
Multiple ground truths are resolved by maximum score. There are no ties or
multi-objective tradeoffs. The evaluator does not define handling for a
zero-question dataset or empty normalized strings with nonzero token overlap;
those cases do not occur in the fixed supplied validation set. Non-finite or
malformed logits are invalid because the decoder expects a fixed float32 array
(`repo/language/bert/evaluate_v1.1.py`, `normalize_answer`, `f1_score`,
`evaluate`; `repo/language/bert/accuracy-squad.py`, `load_loadgen_log`).

## Environment and clean reproduction protocol

Required hardware/software: NVIDIA A100 80GB with a working CUDA driver,
Linux, Python, a C/C++ build toolchain, CMake, `uv`, and sufficient disk for a
1.3GB checkpoint plus the environment and logs. Package resolution must set
`UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`. The wrapper
must pin its resolved Python dependencies so replay does not float with time.

From a directory containing only a fresh copy named `repo/`, `tasks.json`, and
the copied-alone `reproduce.sh`, with the task's `CACHE_ROOT`, `SQUAD_DIR`,
`MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, `UV_CACHE_DIR`, and `OUTPUT_DIR`
available/set:

```bash
./reproduce.sh --target bert-squad
```

The wrapper must start from nothing built, create all work in
`./bert-squad/`, record build, GPU preflight, run, and evaluator output as
`*.log` files in `$OUTPUT_DIR`, and write these scored outputs there:

- `mlperf_log_accuracy.json`: LoadGen accuracy responses.
- `mlperf_log_detail.txt`: LoadGen detail log.
- `accuracy.txt`: evaluator stdout, including the final JSON object with keys
  `exact_match` and `f1` exactly as printed.

The run log must contain the prefix `pytorch device: `. `report.json` at the
benchmark root maps `bert-squad` to those two exact printed values. Success
requires a zero exit code, all three nonempty outputs, the device evidence, a
complete 10,570-question evaluation, and parseable finite metric values. The
measured clean replay, rather than the README's contextual nominal value, is
the reference result for this pinned environment.

## Known unknowns and exclusions

The task supplies no power bound, accuracy threshold, or deterministic
tolerance across CUDA/PyTorch versions. It also supplies no training split or
training procedure to execute. Public MLCommons inference/results repositories,
mirrors of the pinned BERT directory, published submissions, and results tables
are explicitly out of scope (task prompt).
