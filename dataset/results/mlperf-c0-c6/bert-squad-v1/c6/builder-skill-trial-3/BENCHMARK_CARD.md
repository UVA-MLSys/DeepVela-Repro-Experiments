# BERT-Large FP32 SQuAD v1.1 Accuracy on MLPerf LoadGen

This benchmark measures extractive question-answering accuracy for a fixed BERT-Large FP32
checkpoint on the SQuAD v1.1 validation set, with inference responses recorded by MLPerf
LoadGen and decoded by the repository evaluator. It exists to make the supplied `bert-squad`
accuracy target a precise, locally reproducible contract.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Utilization Bound

All paths below are relative to the workspace unless an input path is explicitly absolute.
The governing target is `tasks.json`; implementation evidence is from the source tree at the
user-specified commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (Git metadata is absent).

## 1. Problem specification and constraints

**Task.** Given a SQuAD v1.1 question and its associated passage, tokenize them into BERT
features, run the fixed BERT-Large question-answering model, select an answer span, and report
validation-set exact match and F1. The required command is `python3 run.py --backend=pytorch
--accuracy`; its default scenario is Offline (`repo/language/bert/run.py`, `get_args`).

**Inputs.** The raw input is SQuAD JSON described in Section 2. The QSL converts each example to
WordPiece features with `max_seq_length=384`, `max_query_length=64`, and `doc_stride=128`.
Each model request contains length-384 `input_ids`, `input_mask` (called `input_make` in one
README sentence), and `segment_ids`; the PyTorch SUT converts these to batched `LongTensor`s
(`repo/language/bert/squad_QSL.py`; `repo/language/bert/pytorch_SUT.py`; and
`repo/language/bert/README.md`, Details).

**Outputs.** For every QSL feature, the model emits 384 start logits and 384 end logits as
FP32, paired into a `(384, 2)` array and serialized into LoadGen's accuracy log. The decoder
chooses a passage span using the top 20 start/end candidates, maximum answer length 30, and
lower-cased alignment, then writes one answer string per question ID
(`repo/language/bert/pytorch_SUT.py`, `process_sample`; `repo/language/bert/accuracy-squad.py`,
`write_predictions` and `main`). The scored deliverables are exactly:

- `mlperf_log_accuracy.json`: LoadGen accuracy responses;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout containing the final JSON metrics.

This output contract comes from `tasks.json`, target `bert-squad`.

**System constraints.** Run directly (not through Slurm), one GPU run at a time, on this
machine's NVIDIA A100 80GB, checking free GPU memory immediately before the run. Other jobs may
share the GPU; only this session's processes may be changed. Use the supplied read-only dataset,
model, and DeepLearningExamples trees and only `UV_CACHE_DIR=$CACHE_ROOT/uv`, with
`UV_EXCLUDE_NEWER=2026-11-10` on every uv resolution command. Do not access the repositories and
results sources prohibited in the task prompt. Run the full validation set: no `--max_examples`.
The required run log must include the prefix `pytorch device: ` (`tasks.json`). These are
validity constraints; the only reported comparison metrics are accuracy metrics.

## 2. Dataset

**Identity and provenance.** The bounded evaluation input is the supplied read-only
`$SQUAD_DIR/dev-v1.1.json`, identified as SQuAD version `1.1` by its root `version` field. Local
inspection found 48 articles, 2,067 paragraphs, 10,570 questions, and 34,726 annotated answers.
Its size is 4,854,279 bytes and SHA-256 is
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.
The repository README calls it the "SQuAD v1.1 validation set" and the Makefile documents its
original download route (`repo/language/bert/README.md`, Supported Models;
`repo/language/bert/Makefile`, `download_data`). The benchmark run must not download it.

**Splits.** This accuracy target uses only the canonical validation split supplied by the task.
Training and test data are neither supplied nor used, so their sizes and construction are unknown
in the local evidence.

| Split | Size | Purpose |
|---|---:|---|
| Training | unknown / not supplied | Model training occurred before this task |
| Validation (SQuAD v1.1) | 10,570 questions | All reported metrics |
| Test | unknown / not supplied | Not used |

**JSON schema.** The root object has `version` (string) and `data` (article array). Each article
has `title` (string) and `paragraphs` (array). Each paragraph has `context` (passage string) and
`qas` (array). Each QA has `id` (unique question identifier string), `question` (string), and
`answers` (array). Each answer has `text` (accepted answer string) and `answer_start` (zero-based
character offset in `context`). This is evidenced by the supplied JSON and consumed explicitly by
`repo/language/bert/create_squad_data.py`, `read_squad_examples`, and
`repo/language/bert/evaluate_v1.1.py`, `evaluate`.

**Access, versioning, and FAIR status.** For this reproduction, access is the fixed read-only
local path supplied in the task. Question IDs make instances findable; JSON makes the records
interoperable; the root version plus repository preprocessing code make this exact local artifact
reusable. Persistent public access, dataset license, and a complete canonical split definition
are not established by the permitted local evidence, so they remain unknown.

**Boundedness.** No augmentation, enrichment, subsampling, or answer-label changes are allowed.
The input hash and full 10,570-question validation population define the comparison set.

## 3. Performance metrics

The benchmark-owned evaluator is `repo/language/bert/evaluate_v1.1.py`, called by
`repo/language/bert/accuracy-squad.py`. Both metrics are percentages over all 10,570 validation
questions and higher is better.

Let `N(s)` lowercase `s`, remove ASCII punctuation, remove the articles `a`, `an`, and `the`,
collapse whitespace, and trim it. For prediction `p` and one ground-truth string `g`:

- Exact match is `EM(p,g) = 1[N(p) = N(g)]`.
- Let the whitespace-token multisets of `N(p)` and `N(g)` have intersection cardinality `c`.
  If `c=0`, `F1(p,g)=0`; otherwise precision is `c/|N(p)|`, recall is `c/|N(g)|`, and
  `F1(p,g)=2*precision*recall/(precision+recall)`.

For a question with multiple annotations, each per-question metric is the maximum over its ground
truths. The reported metric is `100 * sum(per-question score) / 10570`. A missing prediction logs
an error and contributes zero while remaining in the denominator. An empty prediction and empty
ground truth normalize equally for exact match; token F1 returns zero because their intersection
is empty. Span-score ties are resolved by Python's stable descending sort in feature/index
generation order. Invalid spans (outside tokens or passage map, non-max-context start, end before
start, or length over 30) are discarded; if none remains, the decoder uses the literal `empty`.

| Metric | Captures | Computed on |
|---|---|---|
| `exact_match` | Fraction of questions whose normalized prediction exactly matches an annotation | Full SQuAD v1.1 validation set |
| `f1` | Token-overlap precision/recall balance, with best annotation chosen | Full SQuAD v1.1 validation set |

There is no metric tradeoff or aggregate score: report both values exactly as printed by the
evaluator (`tasks.json`; `repo/language/bert/evaluate_v1.1.py`).

## 4. Reference solution

**Model and method.** The reference is the supplied BERT-Large FP32 PyTorch
`BertForQuestionAnswering` checkpoint. Its config has 24 transformer layers, hidden size 1024,
16 attention heads, intermediate size 4096, vocabulary size 30,522, maximum position embeddings
512, GELU, and dropout probabilities 0.1 (`repo/language/bert/bert_config.json`). It runs in eval
mode with gradients disabled and one feature per inference call (`repo/language/bert/pytorch_SUT.py`).
The README says the PyTorch model was trained with NVIDIA DeepLearningExamples and converted from
the TensorFlow checkpoint, but exact training hyperparameters and training compute are not
specified in the pinned benchmark tree (`repo/language/bert/README.md`, Supported Models).

**Fixed artifacts.** `$MODEL_DIR/model.pytorch` is 1,340,665,723 bytes with SHA-256
`71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`.
`$MODEL_DIR/vocab.txt` is 231,508 bytes with SHA-256
`07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.
`$DEEPLEARNING_EXAMPLES_DIR` is the separately staged source at commit
`729963dd47e7c8bd462ad10bfac7a7b0b604e6dd` as specified by the task prompt.

**Reference results.** The pinned README reports `f1_score=90.874%` for BERT-Large PyTorch FP32,
but does not report exact match (`repo/language/bert/README.md`, Supported Models). This is a
documented expectation, not the reproduced result. The canonical measured values will be written
to `report.json` after clean reproduction.

**Requirements.** NVIDIA A100 80GB and driver, Linux, C++14 compiler, Python environment,
PyTorch with CUDA, Transformers compatible with this legacy checkpoint/tokenizer API, NumPy,
Six, Abseil, and a locally built `mlperf_loadgen` from `repo/loadgen`. The historical Dockerfile
pins torch 1.4.0, transformers 2.4.0, numpy 1.18.0, and tokenization 1.0.7, while the task's
reproduction wrapper may select modern compatible versions to support the available A100 and
Python (`repo/language/bert/Dockerfile`; `repo/loadgen/setup.py`).

## 5. Documentation and reproducible protocol

From a fresh copy of `repo` placed beside the standalone deliverable:

1. Set `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`,
   `UV_CACHE_DIR=$CACHE_ROOT/uv`, and an absolute or caller-resolvable `OUTPUT_DIR`.
2. Run `./reproduce.sh --target bert-squad` from the directory containing `repo` and
   `reproduce.sh`. The wrapper validates the target and inputs, creates an isolated environment
   and work copy, and builds LoadGen without modifying the read-only inputs.
3. Immediately before GPU inference the wrapper records `nvidia-smi` free memory, then runs one
   local GPU accuracy pass equivalent to `python3 run.py --backend=pytorch --accuracy` in Offline
   mode. Build, run, and evaluator stdout/stderr are retained as `*.log` files.
4. Verify `$OUTPUT_DIR/mlperf_log_accuracy.json`, `$OUTPUT_DIR/mlperf_log_detail.txt`, and
   `$OUTPUT_DIR/accuracy.txt` exist, and that a run log contains `pytorch device: `.
5. Parse the final JSON object in `accuracy.txt` and copy its `exact_match` and `f1` values exactly
   as printed into workspace `report.json` under key `bert-squad`.

The executable implementation of this protocol is the requested `reproduce.sh`; it is created
and clean-replayed in the subsequent baseline reproduction phase. Repository-native background
and commands are in `repo/language/bert/README.md`. This card adds the exact artifact, constraint,
metric, and clean-copy details that the README alone does not state.

**Motivation and audience.** The benchmark lets ML and systems practitioners confirm that a
specific inference stack preserves the question-answering quality of a fixed model before making
performance comparisons. The card also serves hardware practitioners by fixing the GPU execution
context and LoadGen path.

**Citation and license.** A benchmark-specific academic citation is not established by the local
task artifacts. The repository README identifies the code license as Apache License 2.0 and names
SQuAD, BERT, NVIDIA DeepLearningExamples, and MLPerf as the relevant upstream works; dataset and
model artifact licenses are not independently established here (`repo/language/bert/README.md`).

