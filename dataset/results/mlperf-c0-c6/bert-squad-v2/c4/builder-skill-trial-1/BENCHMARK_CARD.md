# BERT-Large FP32 SQuAD v1.1 Offline Accuracy

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large
FP32 checkpoint on the SQuAD v1.1 validation set through the MLPerf LoadGen Offline accuracy
harness. Its purpose is to reproduce exact-match (EM) and token F1 from the pinned source and
immutable inputs.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Utilization Bound

## 1. Problem specification and constraints

**Task.** Given a natural-language question and Wikipedia context, produce one contiguous answer
span. The path tokenizes records into BERT input IDs, attention masks, and segment IDs; runs
BERT-Large for start/end logits; decodes those logits to answer text; and scores against all
annotations. Sources: `tasks.json`; `repo/language/bert/README.md`, `squad_QSL.py`, and
`pytorch_SUT.py`.

**Inputs.** Immutable inputs are `SQUAD_DIR/dev-v1.1.json` (SHA-256
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`),
`MODEL_DIR/model.pytorch` (`71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`),
and `MODEL_DIR/vocab.txt` (`07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`).
The uncased WordPiece QSL uses maximum sequence length 384, maximum query length 64, and document
stride 128; long examples can produce multiple LoadGen samples. Sources: measured hashes and
`repo/language/bert/squad_QSL.py`.

**Model output.** Each LoadGen response is float32 `[sequence_length, 2]`: start logits then end
logits. The accuracy JSON hex-encodes response bytes with `qsl_idx`. Sources:
`pytorch_SUT.py::process_sample` and `accuracy-squad.py::load_loadgen_log`.

**Deliverables.** `OUTPUT_DIR` must contain `mlperf_log_accuracy.json`,
`mlperf_log_detail.txt`, and evaluator stdout as `accuracy.txt`. A run log must contain a line
beginning `pytorch device: `; evaluator output must print `exact_match` and `f1`. Source:
`tasks.json`.

**Constraints.** Run `python3 run.py --backend=pytorch --accuracy` in default Offline scenario,
directly on this machine's NVIDIA A100 80GB (no Slurm); inspect free GPU memory immediately before
the single GPU run. Use source commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, read-only inputs,
only `UV_CACHE_DIR=$CACHE_ROOT/uv`, and `UV_EXCLUDE_NEWER=2026-11-10`. Source: task prompt.

## 2. Dataset

The only supplied evaluation split is SQuAD v1.1 validation: 48 articles, 2,067 paragraphs,
10,570 uniquely identified questions, and 34,726 answer annotations (one to six per question),
measured directly from `dev-v1.1.json` whose version is `1.1`. No train or test data are supplied.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | LoadGen accuracy inference and EM/F1 evaluation |

**Schema.** Top level: `version` string and `data` article array. Article: `title` string and
`paragraphs` array. Paragraph: `context` string and `qas` array. QA: unique `id`, `question`, and
`answers`. Answer: `answer_start` zero-based context character offset and `text`. Source: direct
inspection of the supplied JSON.

**Access and boundedness.** Consume only the hashed local artifact. The README identifies SQuAD
v1.1 validation, the Makefile records its historical retrieval command, and
`create_squad_data.py`/`squad_QSL.py` implement preprocessing. No augmentation, enrichment,
alternate annotations, or alternate split is allowed.

FAIR evidence: instances have unique IDs (Findable); the exact local artifact and historical
network location are recorded (Accessible); structured JSON, strings, and character offsets are
documented (Interoperable); version, hash, and preprocessing code are fixed (Reusable). A
canonical full train/validation/test split is not packaged.

## 3. Performance metrics

Both metrics are percentages in `[0,100]`, higher is better, macro-averaged over 10,570 questions.
Normalize prediction and reference by lowercasing, removing ASCII punctuation, removing articles
`a`, `an`, `the` as whitespace-delimited words, then collapsing whitespace.

- **Exact match:** 1 iff normalized strings are identical, otherwise 0.
- **Token F1:** whitespace-tokenize normalized strings. Let `C` be multiset intersection size,
  `P` prediction tokens, and `G` ground-truth tokens. If `C=0`, score 0 (including two empty
  token lists); otherwise precision=`C/P`, recall=`C/G`, and F1 is their harmonic mean.
- **Aggregation:** for each question take the maximum score over annotated answers, then compute
  `100 * sum(scores) / N`. A missing prediction is empty; no aggregation tie is consequential.

**Logits-to-text binding.** Per feature consider the 20 largest start and 20 largest end logits.
A candidate must map both positions to original document tokens in the same feature, have
`end >= start`, use at most 30 inclusive WordPieces, and use maximum-context starts. Rank by
`start_logit + end_logit`; stable traversal resolves equal scores. Detokenize by joining tokens,
removing WordPiece `##` joins, and projecting tokenized text onto the original whitespace-aligned
document text. On projection failure retain the original document span; with no candidate predict
empty. The reproduction supplies this benchmark-owned binding because the pinned
`accuracy-squad.py` and `evaluate_v1.1.py` explicitly withhold it.

## 4. Reference solution

BERT-Large extractive QA has 24 Transformer layers, hidden size 1,024, 16 heads, intermediate
size 4,096, GELU, vocabulary 30,522, and 512 maximum positions; a QA head emits start/end logits.
Dropout is 0.1 and inference uses `eval()`. The SUT builds `BertForQuestionAnswering`, loads the
FP32 state dictionary, selects CUDA, and returns float32 logits. Sources: `bert_config.json` and
`pytorch_SUT.py`. Training procedure and compute are absent from packaged evidence.

Reference EM/F1 are unknown before the canonical run and must be copied exactly from
`accuracy.txt` into `report.json`. Requirements are the A100 and compatible driver, Python 3.11,
CUDA PyTorch, Transformers, NumPy, absl-py, locally built LoadGen 6.0.17, and the separately staged
DeepLearningExamples import tree. Sources: task prompt, Dockerfile, imports, and
`loadgen/VERSION.txt`.

## 5. Reproducible protocol

1. Place `reproduce.sh` beside a fresh copy of `repo`; export all task-specified input/cache paths
   and a fresh `OUTPUT_DIR`.
2. Run `./reproduce.sh --target bert-squad`; it creates a local environment, stages the permitted
   import tree, and saves setup, preprocessing, run, and evaluator `*.log` files under the target.
3. It records `nvidia-smi`, verifies sufficient free memory, and runs one direct GPU pass whose
   log identifies `pytorch device: cuda:0`.
4. It evaluates the resulting accuracy log with the benchmark-owned repaired binding and writes
   evaluator stdout to `OUTPUT_DIR/accuracy.txt`.
5. Verify all three deliverables are nonempty and parse exact printed values into `report.json`.
6. Replay the standalone script beside a clean repository copy with no target-local build state.

Canonical command: `./reproduce.sh --target bert-squad`; internal required inference command:
`python3 run.py --backend=pytorch --accuracy`.

**Motivation/background.** Extractive QA measures localization of answers within evidence text.
LoadGen exercises the model/data/harness boundary, while EM/F1 measure semantic answer quality.
The repository README describes this as a BERT-Large SQuAD v1.1 inference reference. The supplied
package identifies no academic paper for this exact packaged benchmark, so none is invented.

## Validity and failure policy

A run is invalid with CPU inference, different artifacts, partial questions, altered annotations,
non-Offline scenario, or no pre-run memory check. On failure preserve logs and report only values
actually measured; never substitute published or historical values.
