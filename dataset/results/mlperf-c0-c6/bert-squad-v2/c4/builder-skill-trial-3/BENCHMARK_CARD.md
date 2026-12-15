# BERT-Large fp32 SQuAD v1.1 Accuracy Reproduction

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large
fp32 checkpoint on the SQuAD v1.1 validation set under MLPerf LoadGen's Offline scenario.  It
exists to make the single target in `tasks.json` a precise, clean-replayable accuracy contract.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motifs:** Utilization Bound, Memory Bound

## 1. Problem specification and constraints

**Task.** Given each question and its associated passage in the SQuAD v1.1 validation JSON,
tokenize it into one or more BERT features, run the supplied BERT-Large question-answering model,
convert start/end token logits into one answer string per question, and compare those strings with
the annotated answers. (`tasks.json`; `repo/language/bert/README.md`, “Details”;
`repo/language/bert/create_squad_data.py`.)

**Inputs.** The fixed read-only inputs are `SQUAD_DIR/dev-v1.1.json`,
`MODEL_DIR/model.pytorch`, `MODEL_DIR/vocab.txt`, and the separately staged
`DEEPLEARNING_EXAMPLES_DIR`.  BERT features contain `input_ids`, `input_mask`, and
`segment_ids`, each padded to 384 tokens. Questions are truncated to 64 WordPiece tokens; passage
windows use stride 128. (`repo/language/bert/squad_QSL.py`;
`repo/language/bert/create_squad_data.py`; task prompt.)

The SQuAD JSON top level has `version` and `data`; each `data` item contains `title` and
`paragraphs`; each paragraph contains `context` and `qas`; each QA record contains `id`,
`question`, and one or more `answers`, whose records contain `text` and `answer_start`.
(`SQUAD_DIR/dev-v1.1.json`; fields consumed by `repo/language/bert/create_squad_data.py`.)

**Outputs.** The model emits a float32 start logit and end logit for each of the 384 token
positions. LoadGen serializes these in `mlperf_log_accuracy.json`; post-processing produces one
answer string per question, then prints `exact_match` and `f1`. The scored artifacts are
`mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`.
(`repo/language/bert/pytorch_SUT.py`; `repo/language/bert/accuracy-squad.py`; `tasks.json`.)

**System constraints.** Run directly (not through Slurm), one GPU run at a time, on this machine's
shared NVIDIA A100 80GB after checking free GPU memory. Use PyTorch, BERT-Large fp32, LoadGen
AccuracyOnly mode, and the default Offline scenario. Use only the allowed inputs, system software,
and `UV_CACHE_DIR=$CACHE_ROOT/uv`; every uv resolution sets
`UV_EXCLUDE_NEWER=2026-11-10`. The command interface is
`python3 run.py --backend=pytorch --accuracy`. (`tasks.json`; task prompt;
`repo/language/bert/run.py`.)

## 2. Dataset

**Identity and split.** The benchmark is bounded to the supplied SQuAD v1.1 validation file.
Every question has an `id`, and the validation split contains 10,570 questions (verified directly
from the supplied JSON). No training is performed and no train split is consumed. The source
repository describes this as the “SQuAD v1.1 validation set”; construction and non-overlap details
are not present in the packaged evidence. (`repo/language/bert/README.md`, “Supported Models”;
`SQUAD_DIR/dev-v1.1.json`.)

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | Inference and EM/F1 evaluation |
| Train | Not supplied | Not used |
| Test | Not supplied | Not used |

**Access and provenance.** For this reproduction, data access is the read-only local path
`SQUAD_DIR`; the task identifies the file version as SQuAD v1.1. The packaged repository's
Makefile names an upstream download location, but network acquisition is out of scope and no
dataset license or persistent identifier is established by the supplied evidence.
(`repo/language/bert/Makefile`; task prompt.)

**FAIR status.** Question IDs and the JSON schema make instances findable and interoperable within
this package. Persistent open access, dataset licensing, full version provenance, and a canonical
non-overlap statement are not established by the allowed evidence. Feature generation is fully
specified by `squad_QSL.py` and `create_squad_data.py`.

**Boundedness.** Dataset augmentation, enrichment, changed answers, alternate tokenization, and
post-hoc curation are forbidden. Only deterministic BERT feature-window construction is allowed.

## 3. Performance metrics

Both metrics are macro-averages over questions and are percentages in `[0, 100]`, with higher
values better. For a question with multiple annotated ground truths, take the maximum score over
its ground truths before averaging. An empty prediction is treated as the empty normalized token
sequence and scores zero against every non-empty SQuAD v1.1 answer.

Normalization lowercases text, removes ASCII punctuation characters, removes the English articles
`a`, `an`, and `the` as whole whitespace-delimited words, and collapses whitespace. Let `P` and
`G` be normalized prediction and ground-truth strings and let their whitespace-token multisets be
`p` and `g`.

| Metric | Exact definition | Computed on |
|---|---|---|
| `exact_match` | `100/N * sum_i max_j 1[P_i = G_ij]` | All 10,570 validation questions |
| `f1` | Per answer, `c` is multiset-token overlap. If `c=0`, score 0; otherwise precision=`c/len(p)`, recall=`c/len(g)`, and F1=`2*precision*recall/(precision+recall)`. Then `100/N * sum_i max_j F1(P_i,G_ij)`. If both token lists are empty, exact equality gives 1; if exactly one is empty, 0. | All 10,570 validation questions |

No ties occur in metric aggregation. Logit post-processing breaks equal candidate scores by stable
candidate enumeration order. Invalid/non-finite logits are not valid benchmark outputs. Missing or
duplicate question predictions make evaluation fail rather than silently changing the denominator.

The repository contains the evaluator interfaces but deliberately withholds their implementation,
so these formulas are the benchmark-owned contract used by the replay implementation.
(`repo/language/bert/evaluate_v1.1.py`; `repo/language/bert/accuracy-squad.py`.)

## 4. Reference solution

**Method.** The supplied checkpoint is a 24-layer BERT-Large question-answering model configured
by `bert_config.json`: hidden size 1024, 16 attention heads, intermediate size 4096, GELU,
maximum 512 positions, and vocabulary size 30,522. It is loaded through Transformers'
`BertForQuestionAnswering` and evaluated in fp32 without gradients. Feature windows are length 384
with stride 128. (`repo/language/bert/bert_config.json`;
`repo/language/bert/pytorch_SUT.py`; `repo/language/bert/squad_QSL.py`.)

**Candidate binding.** For each feature, enumerate valid inclusive start/end WordPiece spans with
start and end independently selected from their top 20 logits; require mapped passage tokens,
maximum-context start tokens, end >= start, and length <= 30 tokens. Rank by start+end logit,
retain up to 20 unique de-tokenized candidates, select the highest scoring candidate, and map
WordPieces back onto the original passage text by whitespace-stripped character alignment. These
fixed rules restore the binding that the packaged evaluator interface says is withheld.

**Results.** `exact_match` and `f1` are initially unknown and must be populated only from the clean
measured replay. They are not supplied in `tasks.json` or the repository documentation.

**Requirements.** NVIDIA A100 80GB; Linux; CUDA-capable PyTorch; Python; Transformers compatible
with the separately staged DeepLearningExamples tokenization module; NumPy; absl-py; six; and a
locally built `mlperf_loadgen` from `repo/loadgen`. Exact resolved versions are recorded by the
replay's build log and environment lock/export. (`repo/loadgen/setup.py`;
`repo/language/bert/pytorch_SUT.py`; task prompt.)

## 5. Reproducible protocol

From a directory containing a fresh metadata-free copy named `repo`, copy `reproduce.sh` beside it
and run:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples-c4"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The script must validate paths, build a target-local environment and LoadGen, stage only the
needed repository and allowed dependency input, check `nvidia-smi` immediately before inference,
run `python3 run.py --backend=pytorch --accuracy`, save every build/run/evaluator log as `*.log`,
verify that a run log contains `pytorch device: `, run the evaluator on LoadGen's accuracy log, and
copy the three declared outputs to `OUTPUT_DIR`. A second clean-copy execution is the acceptance
test. (`tasks.json`; task prompt.)

**Motivation and background.** Extractive QA tests whether a language model can locate an answer
span grounded in a supplied passage. This contract isolates the accuracy behavior of the packaged
MLPerf BERT reference path and makes the deliberately removed logits-to-score stage explicit,
while retaining LoadGen as the inference/output protocol. The intended users are ML systems
practitioners comparing reproducible inference implementations.

**Citation status.** No academic citation is supplied by the allowed benchmark artifacts. The
repository README identifies MLPerf Inference and SQuAD v1.1 but does not provide a paper citation.

## Submission and validity checks

A valid run produces all three declared artifacts, evaluator stdout containing exactly parseable
`exact_match` and `f1` values, a LoadGen detail log, and a `*.log` line beginning
`pytorch device: `. The reported values in `report.json` must be copied exactly from evaluator
stdout. Runs using another dataset, checkpoint, backend, precision, scenario, or partial
`--max_examples` subset are invalid.

