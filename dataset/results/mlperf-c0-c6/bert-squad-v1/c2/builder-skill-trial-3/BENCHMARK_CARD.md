# BERT-Large FP32 SQuAD v1.1 Accuracy on NVIDIA A100

This benchmark measures extractive question-answering quality for the supplied BERT-Large
FP32 checkpoint on the canonical SQuAD v1.1 validation set, using MLPerf LoadGen's Offline
accuracy mode and the repository-owned SQuAD evaluator. It exists here as a bounded
reproduction target for the source tree identified in `prompt.md` as commit
`3fbc329939999c13d0a7b5e67fb2092287e06047`.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Utilization Bound

## 1. Problem specification and constraints

**Task.** Given a SQuAD v1.1 question and its associated Wikipedia passage, use the supplied
BERT-Large FP32 question-answering model to produce an answer span. Run the complete validation
set through `python3 run.py --backend=pytorch --accuracy` in the default Offline scenario, then
post-process LoadGen's logits with `accuracy-squad.py` and score the resulting strings with
`evaluate_v1.1.py`. Sources: `tasks.json`; `repo/language/bert/README.md` (Supported Models,
Commands, Details); `repo/language/bert/run.py` (`get_args`, `main`).

**Inputs.** The immutable source inputs are:

- `SQUAD_DIR/dev-v1.1.json`, SQuAD version 1.1 JSON, SHA-256
  `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`;
- `MODEL_DIR/model.pytorch`, SHA-256
  `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`;
- `MODEL_DIR/vocab.txt`, SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`;
- BERT configuration `repo/language/bert/bert_config.json`, SHA-256
  `bfa42236d269e2aeb3a6d30412a33d15dbe8ea597e2b01dc9518c63cc6efafcb`.

The model-facing tensors are token IDs, attention/input mask, and segment IDs; model outputs are
start and end logits (`repo/language/bert/README.md`, Details; `pytorch_SUT.py`,
`process_sample`). The exact reference conversion from question/passage text to overlapping model
windows is **not specified by the packaged evidence**: `create_squad_data.py` deliberately raises
from `convert_examples_to_features`, and `squad_QSL.py` requires supplied feature records. The
reproduction must repair this gap locally and preserve the generated feature records as evidence.

**Outputs.** The required scored artifacts in `OUTPUT_DIR` are
`mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and `accuracy.txt`. The accuracy log contains
one binary tensor response per LoadGen query; the evaluator stdout must end with a JSON object
containing `exact_match` and `f1`. Source: `tasks.json`; `accuracy-squad.py`, `load_loadgen_log`
and `main`.

**System constraints.** Execute directly, one GPU run at a time, on this machine's shared NVIDIA
A100 80GB after checking free memory; do not use Slurm. Use only the fixed read-only inputs and
`UV_CACHE_DIR` named in `prompt.md`; package resolution must set
`UV_EXCLUDE_NEWER=2026-11-10`. Run the PyTorch backend in FP32 and LoadGen Offline AccuracyOnly
mode. Every build, run, and evaluator log is a `*.log` file under `<target>/out`. Source:
`prompt.md`; `tasks.json`; `run.py`.

## 2. Dataset

**Summary and split.** The only benchmark split is the supplied SQuAD v1.1 validation file: 48
articles, 2,067 passages, and 10,570 questions. It is a fixed held-out validation split; no
training split is supplied or used by this reproduction. Counts are obtained directly from
`SQUAD_DIR/dev-v1.1.json`; the file hash above fixes its version.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | LoadGen inference and EM/F1 evaluation |

**Schema.** The root JSON object contains `version` and `data`. Each `data` article contains
`title` and `paragraphs`; each paragraph contains `context` and `qas`; each question-answer record
contains unique string `id`, `question`, and `answers`; each answer contains integer
`answer_start` and string `text`. Evidence: the supplied JSON and
`repo/language/bert/create_squad_data.py`, `read_squad_examples`.

**Access, provenance, and boundedness.** This reproduction is allowed to read the fixed local
path only. The repository README identifies the dataset as SQuAD v1.1 and provides a download
command, but the packaged card evidence does not state its license or a persistent dataset
identifier. Augmentation, enrichment, training, and changing question membership are forbidden.
Only deterministic tokenization/windowing required to present the fixed examples to BERT is
allowed.

FAIR status: question instances are findable through unique `id` values and use interoperable
JSON; local access is specified for this run. Persistent open access, license evidence, and a
complete versioned preprocessing implementation are absent from the packaged evidence.

## 3. Performance metrics

Both metrics are percentages over the validation questions and are higher-is-better. Evaluation
normalizes prediction and each ground truth by lowercasing, removing ASCII punctuation, removing
the articles `a`, `an`, and `the`, then collapsing whitespace. With multiple reference answers,
each question receives the maximum score over references. Unanswered question IDs score zero.
Evidence: `repo/language/bert/evaluate_v1.1.py`.

| Metric | Exact definition | Edge cases |
|---|---|---|
| Exact match | `100 * sum_q max_a 1[normalize(pred_q) == normalize(a)] / N` | Missing prediction contributes 0. Empty strings compare after normalization. |
| Token F1 | For each answer, take the multiset intersection of normalized whitespace tokens; precision is overlap/predicted-token count, recall is overlap/reference-token count, and F1 is `2PR/(P+R)`. Report `100 * sum_q max_a F1(pred_q,a) / N`. | Zero token overlap returns 0 before division. Missing prediction contributes 0. The checked-in evaluator has no explicit guard for two empty normalized token lists; the fixed SQuAD references avoid that case. |

This is a two-metric accuracy benchmark, not a Pareto benchmark. Neither throughput nor latency is
reported from this AccuracyOnly run.

## 4. Reference solution

**Method.** The supplied checkpoint is BERT-Large FP32 for extractive QA. Its configuration is 24
Transformer layers, hidden size 1,024, 16 attention heads, intermediate size 4,096, vocabulary
30,522, maximum position embeddings 512, GELU activations, and dropout probability 0.1. The
PyTorch SUT constructs `BertForQuestionAnswering`, loads `model.pytorch`, moves it to CUDA when
available, evaluates one LoadGen feature window at a time, and returns paired start/end logits.
Evidence: `bert_config.json`; `pytorch_SUT.py`.

**Post-processing.** For each feature, consider the 20 best starts and ends, reject spans outside
the passage mapping, spans lacking maximum context, reversed spans, and spans longer than 30
tokens, then select the highest joint start/end score and project WordPiece text back to the
original passage. Evidence: `accuracy-squad.py`, `write_predictions`.

**Reference results.** The canonical full replay measured `exact_match` =
`83.68968779564806` and `f1` = `90.87487229720105`. These values are printed by the
repository-owned evaluator in `bert-squad/out/accuracy.txt` and recorded without rounding in
`report.json`.

**Requirements.** NVIDIA A100 80GB, CUDA-capable PyTorch, Transformers with the legacy BERT import
contract used by the separately staged DeepLearningExamples tree, NumPy, six, absl-py, and the
repository-built MLPerf LoadGen extension. Exact resolved versions and build commands must be
captured by `reproduce.sh` and its build log because the repository Dockerfile's historical pins
are not compatible evidence for the current host by themselves.

## 5. Documentation and reproducible protocol

From a clean copy of `repo` placed beside `reproduce.sh`:

1. Export the fixed `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`,
   `DEEPLEARNING_EXAMPLES_DIR`, `UV_CACHE_DIR`, and a writable `OUTPUT_DIR`.
2. Run `./reproduce.sh --target bert-squad`. The script must validate its target, create all
   writable state beneath `./bert-squad`, resolve/build dependencies with
   `UV_EXCLUDE_NEWER=2026-11-10`, and leave every log in `OUTPUT_DIR`.
3. The script checks `nvidia-smi` immediately before inference, stages the immutable inputs without
   modifying them, generates and records the missing BERT feature presentation, runs
   `python3 run.py --backend=pytorch --accuracy` in Offline mode, and invokes
   `accuracy-squad.py` on the produced LoadGen accuracy log.
4. Verify the three required output files exist, `mlperf_log_detail.txt` contains the required
   target log evidence, and `accuracy.txt` ends in the metric JSON. Copying only `reproduce.sh`
   beside another fresh repository copy must be sufficient to repeat the run.

**Motivation/background.** SQuAD extractive QA tests whether a language model can locate answer
spans grounded in a supplied passage. Wrapping the model with LoadGen makes the inference path
explicit and produces replayable response logs, while the official-style EM/F1 evaluator measures
answer-string quality. Sources: `repo/language/bert/README.md`; `evaluate_v1.1.py`.

**Citation status.** The repository README identifies MLPerf Inference and SQuAD v1.1 but the
packaged, permitted evidence does not include an academic citation. Commit identity is supplied by
`prompt.md`; the source copy has no Git metadata.
