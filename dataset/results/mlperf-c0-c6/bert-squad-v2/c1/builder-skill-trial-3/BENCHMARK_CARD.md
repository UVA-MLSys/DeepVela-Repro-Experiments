# BERT-Large SQuAD v1.1 PyTorch accuracy benchmark

## Identity and scope

- **Target ID:** `bert-squad` (`tasks.json`).
- **Pinned source:** the supplied `repo/` tree represents commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata (task prompt).
- **Motifs:** Computational Science & AI; primary AI/ML motif Reasoning &
  Generalization; computing motif Latency Bound because the reference SUT
  processes samples serially (`repo/language/bert/pytorch_SUT.py`,
  `issue_queries`).
- **Purpose:** measure extractive question-answering quality of the supplied
  fp32 BERT-Large checkpoint on SQuAD v1.1 validation. The README's nominal
  F1=90.874% is context, not a threshold (`repo/language/bert/README.md`,
  “Supported Models”).

## Problem and constraints

For each SQuAD question/context pair, tokenize into BERT features, infer start
and end span logits, decode one answer per question, and compare it with every
annotated answer (`repo/language/bert/README.md`, “Details”;
`accuracy-squad.py`; `evaluate_v1.1.py`). The canonical command is
`python3 run.py --backend=pytorch --accuracy`; `run.py` defaults to Offline and
selects AccuracyOnly mode for `--accuracy`.

Run directly on this machine's NVIDIA A100 80GB, never through Slurm. Record
free GPU memory with `nvidia-smi` immediately before the run and launch only if
at least 8192 MiB is free. Run at most one GPU workload at a time. CUDA use is
mandatory and the run log must contain `pytorch device: cuda:0`; the unmodified
SUT otherwise silently falls back to CPU (`pytorch_SUT.py`, constructor). This
accuracy target reports no latency or throughput metric.

## Dataset and schema

The immutable dataset is `$SQUAD_DIR/dev-v1.1.json`, SHA-256
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.
It is SQuAD JSON with top-level `version` and `data`; articles contain `title`
and `paragraphs`; paragraphs contain `context` and `qas`; each QA has unique
`id`, `question`, and one or more `answers` with `text` and zero-based
`answer_start` (`create_squad_data.py`; `evaluate_v1.1.py`). Direct inspection
of the supplied file gives version 1.1, 48 articles, and 10,570 questions.

Evaluate the complete canonical validation split: no augmentation, enrichment,
or `--max_examples` truncation. No training or test split is supplied for this
target. Conversion uses maximum sequence length 384, maximum question length
64, and document stride 128 (`squad_QSL.py`). A LoadGen sample is a tokenized
feature containing `input_ids`, `input_mask`, and `segment_ids`; long contexts
can create multiple features, so the run contains 10,833 features. Feature
indices identify LoadGen responses and QA `id` identifies decoded predictions
(`squad_QSL.py`; `accuracy-squad.py`; `repo/loadgen/mlperf.conf`).

The local read-only cache is the required access mechanism. The README and
Makefile document original public sources, but network retrieval is neither
needed nor permitted as a replacement for the hashed inputs.

## Model and reference solution

- `$MODEL_DIR/model.pytorch`, SHA-256
  `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`.
- `$MODEL_DIR/vocab.txt`, SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.
- BERT-Large for question answering, configured by `bert_config.json` and
  instantiated by `pytorch_SUT.py`; provenance, conversion, and upstream
  training source are documented in the README.
- Read-only NVIDIA DeepLearningExamples commit
  `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd` at
  `$DEEPLEARNING_EXAMPLES_DIR`, imported by the SUT and preprocessing pipeline
  (task prompt).

`reproduce.sh` is the environment wrapper. It copies `repo/` under
`./bert-squad/`, stages immutable inputs with symlinks, builds local LoadGen,
installs pinned dependencies solely through `$UV_CACHE_DIR`, and minimally
instruments the copied SUT to print its selected device. This is required
because the pinned Makefile assumes downloads and a Git submodule and the SUT
lacks the required device line (`Makefile`; `pytorch_SUT.py`). Source inputs
remain unmodified.

## Metrics

The benchmark-owned evaluator is `accuracy-squad.py`, which decodes float32
start/end logits from the LoadGen accuracy log and invokes
`evaluate_v1.1.py`. Normalization lowercases, strips ASCII punctuation, removes
the articles “a”, “an”, and “the”, and collapses whitespace.

- For question i, EM_i is 1 when the normalized prediction equals any
  normalized reference and 0 otherwise. `exact_match = 100 * sum(EM_i) / N`.
- For each prediction/reference pair, tokenize normalized strings on
  whitespace and compute multiset overlap. With no overlap, F1 is 0; otherwise
  precision is overlap/prediction tokens, recall is overlap/reference tokens,
  and pair F1 is their harmonic mean. Take the maximum over references and
  report `f1 = 100 * sum(F1_i) / N`.

Both metrics are percentages and higher is better. Missing predictions score
zero. Multiple references use their maximum score. There are no metric ties or
multi-objective tradeoffs. The evaluator does not define a zero-question
dataset; that case cannot occur for the hashed dataset. Malformed, non-finite,
or wrong-shaped logits are invalid (`evaluate_v1.1.py`, `normalize_answer`,
`f1_score`, `evaluate`; `accuracy-squad.py`, LoadGen decoding).

## Clean reproduction protocol

Requirements are Linux, Python 3.11, `uv`, C/C++ build tools, CMake, a working
CUDA driver, the A100 80GB, and disk for the 1.3GB checkpoint, environment,
feature cache, and logs. Every uv resolution command must use
`UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`; resolved
versions are recorded in `./bert-squad/requirements.lock`.

From one directory containing a fresh `repo/`, `tasks.json`, and copied-alone
`reproduce.sh`, with the task's cache variables and `OUTPUT_DIR` set, run:

```bash
./reproduce.sh --target bert-squad
```

The wrapper starts with nothing built, keeps work in `./bert-squad/`, and puts
all build, preflight, run, and evaluator logs (`*.log`) in `OUTPUT_DIR`. It
must produce nonempty `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and
`accuracy.txt`. The latter must contain the evaluator's exactly printed JSON
keys `exact_match` and `f1`. Success also requires exit status zero, device
evidence, all 10,833 feature responses, evaluation of all 10,570 questions,
and finite parseable results. Root `report.json` maps `bert-squad` to the exact
printed numeric values. The measured clean replay is the reference result.

## Unknowns and exclusions

No power bound, accuracy threshold, cross-version determinism tolerance,
training split, or training run is specified. Public MLCommons inference and
results repositories, byte-equivalent mirrors, published submissions, and
results tables are excluded by the task prompt.
