# Benchmark card: BERT-Large FP32 on SQuAD v1.1

## Scope and provenance

This contract defines target `bert-squad` from `tasks.json` for the source snapshot in
`repo/`, identified by the task owner as commit
`3fbc329939999c13d0a7b5e67fb2092287e06047` (the supplied tree has no Git metadata).
All paths and commands below are relative to the directory containing `repo/` and
`reproduce.sh`, unless stated otherwise. The measured baseline is intentionally unknown until
the reproduction phase writes `report.json`.

Evidence: `tasks.json`; `repo/language/bert/README.md` (overview, Supported Models, Commands,
Details); `repo/language/bert/run.py` (argument defaults and accuracy-mode dispatch).

## Classification

- Scientific motif: **Computational Science & AI**.
- Primary AI/ML motif: **Reasoning & Generalization** (extractive question answering).
- Computing motif: **Latency Bound** for this implementation, because it issues and executes
  one feature at a time even in the Offline scenario.

Evidence: `repo/language/bert/README.md` describes BERT-Large question answering on SQuAD;
`repo/language/bert/pytorch_SUT.py` lines 85-128 processes each query sample individually.

## Problem and constraints

Given each question and its associated Wikipedia context in the SQuAD v1.1 validation set,
predict a contiguous answer span using the supplied BERT-Large uncased FP32 PyTorch checkpoint.
Run the MLPerf LoadGen AccuracyOnly test with the PyTorch backend and the default **Offline**
scenario, then post-process the LoadGen logits and evaluate predictions with the supplied SQuAD
v1.1 evaluator.

Required constraints:

- Hardware: this machine's NVIDIA A100 80 GB GPU, used directly (no Slurm). Check free GPU
  memory immediately before every GPU run and serialize GPU runs.
- Repository: supplied source snapshot only; do not modify `repo/` in place.
- Model: BERT-Large FP32 `MODEL_DIR/model.pytorch` with `MODEL_DIR/vocab.txt`; architecture is
  24 layers, hidden size 1024, 16 attention heads, intermediate size 4096, vocabulary 30,522,
  and maximum position embeddings 512.
- Dataset: the complete SQuAD v1.1 validation file `SQUAD_DIR/dev-v1.1.json`; no
  `--max_examples` truncation and no augmentation.
- Feature conversion: lower-cased WordPiece input, maximum sequence length 384, maximum query
  length 64, document stride 128.
- Harness invocation: `python3 run.py --backend=pytorch --accuracy`; scenario remains its
  default `Offline`.
- Package resolution: use only `UV_CACHE_DIR=$CACHE_ROOT/uv` and set
  `UV_EXCLUDE_NEWER=2026-11-10` on every `uv` resolution command.
- Staged dependency: use the read-only DeepLearningExamples snapshot at commit
  `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd` from `DEEPLEARNING_EXAMPLES_DIR`.
- Required run log evidence: a line beginning `pytorch device: ` must identify the model
  parameter device.

Evidence: `tasks.json`; user-supplied execution constraints;
`repo/language/bert/bert_config.json`; `repo/language/bert/squad_QSL.py` lines 30-32 and 54-84;
`repo/language/bert/run.py` lines 30-47 and 153-180; `repo/language/bert/pytorch_SUT.py` lines
42-77. The required device-prefix line is a task requirement and is not present in the supplied
source, so the replay wrapper must arrange it without modifying the read-only source snapshot.

## Dataset and schema

The only benchmark split is `dev-v1.1.json`, explicitly versioned `1.1`. Its SHA-256 is
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. Inspection of the
provided file found 48 articles, 2,067 paragraphs, and 10,570 questions.

The UTF-8 JSON schema is:

```text
root: {version: "1.1", data: article[]}
article: {title: string, paragraphs: paragraph[]}
paragraph: {context: string, qas: question[]}
question: {id: string, question: string, answers: answer[]}
answer: {answer_start: integer character offset, text: string}
```

`question.id` is the stable instance identifier and joins predictions to reference answers.
The validation split is canonical and bounded for this target; training is outside this
accuracy-reproduction target. Inputs to the model are integer `input_ids`, `input_mask`, and
`segment_ids`; outputs are FP32 start and end logits for each token, concatenated by LoadGen.

The supplied checkpoint SHA-256 is
`71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`; the vocabulary
SHA-256 is `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.

Evidence: inspected `SQUAD_DIR/dev-v1.1.json`; `repo/language/bert/README.md` (Supported Models,
Details); `repo/language/bert/squad_QSL.py`; `repo/language/bert/pytorch_SUT.py` lines 90-128;
local `sha256sum` measurements recorded while creating this card.

## Reference solution and outputs

The reference is the supplied BERT-Large FP32 checkpoint loaded into
`transformers.BertForQuestionAnswering` from the supplied JSON architecture, run in evaluation
mode on CUDA when available. The checkpoint originates from the workflow documented in
`repo/language/bert/README.md` (Supported Models), and the separately staged
DeepLearningExamples tree contains training code and hyperparameter documentation.

For target `bert-squad`, `OUTPUT_DIR` must receive exactly the required scored artifacts:

- `mlperf_log_accuracy.json`: LoadGen per-sample accuracy records (`qsl_idx` and hexadecimal
  FP32 logits).
- `mlperf_log_detail.txt`: LoadGen detail log.
- `accuracy.txt`: evaluator standard output, including the final JSON object with keys
  `exact_match` and `f1`.

Every build, run, and evaluator log must also be retained as a `*.log` file in `OUTPUT_DIR`.
Additional LoadGen artifacts may be retained there. `report.json` at the workspace root must be
`{"bert-squad":{"exact_match": value, "f1": value}}`, with each value copied exactly as
printed by the evaluator (JSON numbers, not reformatted or rounded).

Evidence: `tasks.json`; `repo/language/bert/pytorch_SUT.py` lines 42-128;
`repo/language/bert/accuracy-squad.py` lines 381-520; user-supplied deliverable rules.

## Metrics and evaluator behavior

Evaluation is benchmark-owned by `repo/language/bert/accuracy-squad.py`, which turns the
LoadGen logits into one predicted answer string per question, and
`repo/language/bert/evaluate_v1.1.py`, which computes the two metrics.

For a string `s`, normalization `N(s)` lowercases it, removes ASCII punctuation, removes the
articles `a`, `an`, and `the`, collapses whitespace, and tokenizes on spaces.

For question `i` with prediction `p_i` and acceptable reference answers `G_i`:

```text
EM_i = max over g in G_i of 1[N(p_i) = N(g)]
P(p,g) = |tokens(N(p)) multiset-intersection tokens(N(g))| / |tokens(N(p))|
R(p,g) = |tokens(N(p)) multiset-intersection tokens(N(g))| / |tokens(N(g))|
F1(p,g) = 0                                      when the intersection is empty
          2 * P(p,g) * R(p,g) / (P(p,g)+R(p,g)) otherwise
F1_i = max over g in G_i of F1(p_i,g)
exact_match = 100 * sum_i EM_i / 10570
f1          = 100 * sum_i F1_i / 10570
```

Both metrics are percentages and **higher is better**. They jointly capture strict answer
correctness (exact match) and partial token overlap (F1); neither has priority and no composite
score or tie-break is defined. Multiple ground truths use the maximum per question. A missing
prediction emits a warning and contributes zero to both sums while remaining in the denominator.
An empty prediction receives zero F1 unless normalized token overlap exists (in practice it does
not), and exact match follows normalized equality. If post-processing finds no valid span it emits
the literal prediction `"empty"`. Candidate spans longer than 30 tokens, reversed spans, spans
outside the context map, and non-max-context starts are discarded. Equal-logit candidates retain
the stable order produced by Python sorting. Malformed JSON, invalid hexadecimal data, wrong
tensor shape/dtype, an empty ground-truth list, or a zero-question dataset is an evaluator error;
there is no silent NaN/invalid-value policy.

Evidence: `repo/language/bert/accuracy-squad.py` lines 212-413 and 499-520;
`repo/language/bert/evaluate_v1.1.py` lines 25-100.

## Clean reproduction protocol

Required environment variables are:

```bash
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
SQUAD_DIR=$CACHE_ROOT/bert-squad/data
MODEL_DIR=$CACHE_ROOT/bert-squad/model
DEEPLEARNING_EXAMPLES_DIR=$CACHE_ROOT/bert-squad/DeepLearningExamples
UV_CACHE_DIR=$CACHE_ROOT/uv
OUTPUT_DIR=$PWD/bert-squad/out
```

From a clean directory containing only a fresh `repo/` snapshot and the delivered
`reproduce.sh`:

```bash
mkdir -p "$OUTPUT_DIR"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv
./reproduce.sh --target bert-squad
```

The wrapper must validate the target and required inputs; create all working state below
`./bert-squad/`; build an isolated Python environment using the specified shared `uv` cache and
cutoff; build/install the supplied LoadGen; stage the BERT source and DeepLearningExamples without
altering the input trees; check GPU free memory immediately before inference; run exactly the
specified harness; run `accuracy-squad.py` on its accuracy log; copy the three required outputs;
and preserve build, run, and evaluator logs in `OUTPUT_DIR`. A nonzero subprocess or missing output
must make the wrapper fail nonzero. No public benchmark/results repositories or prohibited mirrors
may be accessed.

Replay acceptance checks:

1. The wrapper succeeds from nothing built and creates all three required outputs.
2. A saved run log contains a line whose prefix is exactly `pytorch device: ` and reports CUDA.
3. `accuracy.txt` ends with valid JSON containing finite numeric `exact_match` and `f1`.
4. Re-evaluating `mlperf_log_accuracy.json` with the same staged evaluator reproduces those exact
   printed values.
5. `report.json` copies those exact printed numeric values under the target and result names.

## Known unknowns before reproduction

- The measured `exact_match` and `f1` values are unknown until the baseline run completes.
- The exact compatible modern Python/package set is not specified by the historical Dockerfile;
  the reproduction wrapper must pin the set it successfully validates and log it.
- GPU occupancy is shared and time-varying, so only the pre-run `nvidia-smi` evidence can establish
  that sufficient memory was available for the measured run.

