# BERT-Large FP32 SQuAD v1.1 Offline Accuracy

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large
FP32 checkpoint on the SQuAD v1.1 validation set through the MLPerf LoadGen Offline accuracy
harness. Its purpose in this workspace is to reproduce the exact-match (EM) and token F1 values
from the pinned source tree and immutable input artifacts.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Utilization Bound

## 1. Problem specification and constraints

**Task.** Given a natural-language question and a Wikipedia context paragraph, produce one
contiguous answer span from that context. The reference path tokenizes the data into BERT input
IDs, attention masks, and segment IDs, runs BERT-Large for start and end logits, converts those
logits back to answer text, and scores the text against all supplied annotations. Sources:
`tasks.json` (`bert-squad.task_prompt`), `repo/language/bert/README.md` (Details),
`repo/language/bert/squad_QSL.py`, and `repo/language/bert/pytorch_SUT.py`.

**Inputs.** The immutable inputs are:

- `SQUAD_DIR/dev-v1.1.json`, SHA-256
  `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`;
- `MODEL_DIR/model.pytorch`, SHA-256
  `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`;
- `MODEL_DIR/vocab.txt`, SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.

The QSL uses uncased BERT WordPiece tokenization, `max_seq_length=384`,
`max_query_length=64`, and `doc_stride=128`. A long example can create more than one LoadGen
sample. Sources: `repo/language/bert/squad_QSL.py` and the measured input hashes above.

**Model output.** Each LoadGen response is a float32 array shaped `[sequence_length, 2]`; column
0 contains start logits and column 1 end logits. The accuracy log hex-encodes the response bytes
and associates them with `qsl_idx`. Sources: `repo/language/bert/pytorch_SUT.py` (`process_sample`)
and `repo/language/bert/accuracy-squad.py` (`load_loadgen_log`).

**Required deliverables.** `OUTPUT_DIR` must contain `mlperf_log_accuracy.json`,
`mlperf_log_detail.txt`, and `accuracy.txt`. The run log must contain a line beginning
`pytorch device: `. `accuracy.txt` must be evaluator stdout and must print `exact_match` and `f1`.
Source: `tasks.json` (`results`, `outputs`, and `log_lines`).

**System constraints.** Run `python3 run.py --backend=pytorch --accuracy` in the default Offline
scenario, directly on this machine's NVIDIA A100 80GB GPU, never through Slurm. Check currently
free GPU memory before each GPU run and perform only one GPU run at a time. The checkpoint and
dataset are read-only, the source is commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, and package
resolution must use only `UV_CACHE_DIR=$CACHE_ROOT/uv` with
`UV_EXCLUDE_NEWER=2026-11-10`. Source: task specification and `tasks.json`.

## 2. Dataset

**Summary and split.** The sole evaluation split is SQuAD v1.1 validation: 48 articles, 2,067
paragraph records, and 10,570 questions. All 10,570 question IDs are unique; each question has
one to six annotated answer objects. Counts are direct measurements of the supplied
`dev-v1.1.json`; its top-level `version` is `1.1`. No training or test split is supplied for this
reproduction, and the benchmark does not claim that the package defines a complete canonical
train/validation/test partition.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | LoadGen accuracy inference and EM/F1 evaluation |

**JSON schema.** The top level has `version` (string) and `data` (article array). Each article has
`title` (string) and `paragraphs` (array). Each paragraph has `context` (string) and `qas`
(array). Each QA object has `id` (unique string), `question` (string), and `answers` (array).
Each answer has `answer_start` (zero-based character offset into `context`) and `text` (string).
Source: direct inspection of `SQUAD_DIR/dev-v1.1.json`.

**Access, versioning, and boundedness.** This run consumes only the immutable local artifact at
`SQUAD_DIR/dev-v1.1.json`; the repository README identifies it as SQuAD v1.1 validation and the
Makefile records its historical retrieval command. `create_squad_data.py` and `squad_QSL.py`
provide preprocessing. No augmentation, enrichment, alternate annotations, or alternate split is
permitted.

FAIR assessment for this package:

- Findable: yes; question instances have unique IDs and the schema is documented above.
- Accessible: yes; the package provides the exact local artifact and the Makefile records a
  network retrieval location.
- Interoperable: yes; it is structured JSON with explicit text, IDs, and character offsets.
- Reusable: yes; version 1.1, immutable hash, and preprocessing code are recorded.
- Canonical full split set: no; this reproduction supplies only validation.

## 3. Performance metrics

Both metrics are percentages in `[0, 100]`, evaluated per question and macro-averaged across the
10,570 questions. Higher is better. For a question with multiple annotated answers, use the
maximum score over its ground truths. The contract below supplies the exact behavior missing from
the packaged stubs in `accuracy-squad.py` and `evaluate_v1.1.py`; those stubs and `tasks.json`
establish the required function and result names.

Before comparison, normalize predicted and reference strings by: lowercase; remove ASCII
punctuation; remove the English articles `a`, `an`, and `the` as whitespace-delimited words; and
collapse whitespace. The empty string therefore has zero tokens.

- **Exact match:** per-answer score is 1 if the normalized strings are identical, else 0.
- **Token F1:** tokenize normalized strings on whitespace. Let `C` be the multiset intersection
  size, `P` the prediction-token count, and `G` the ground-truth-token count. If `C=0`, F1 is 0
  (including two empty token lists); otherwise precision is `C/P`, recall is `C/G`, and
  `F1 = 2*precision*recall/(precision+recall)`.
- **Aggregation:** for metric `m`,
  `100 * sum_q max_{a in answers(q)} m(prediction(q), a) / N`. An absent prediction is treated as
  the empty string. There are no ties affecting this aggregation.

**Logits-to-text binding.** For each feature, consider the 20 highest-logit start positions and
20 highest-logit end positions. A candidate is valid only when both positions map to original
document tokens, belong to the same feature, the end is not before the start, and the inclusive
WordPiece length is at most 30. Rank candidates by `start_logit + end_logit`; descending-score
ties retain stable feature/index traversal order. Detokenize the winning span by joining tokens,
removing ` ##` WordPiece joins, and projecting the tokenized text back onto the original document
text after whitespace-token alignment. If projection fails, retain the original document span;
if there is no valid candidate, predict the empty string. This binding is benchmark-owned repair
code because the pinned files explicitly withhold it (`repo/language/bert/accuracy-squad.py` and
`evaluate_v1.1.py`).

## 4. Reference solution

**Method.** BERT-Large for extractive QA has 24 Transformer layers, hidden size 1,024,
16 attention heads, intermediate size 4,096, GELU activation, vocabulary size 30,522, and maximum
position embeddings 512. A linear QA head produces start and end logits. Dropout probabilities
are 0.1 but inference calls `eval()`. Sources: `repo/language/bert/bert_config.json` and
`repo/language/bert/pytorch_SUT.py`.

**Checkpoint and implementation.** The FP32 state dictionary is `MODEL_DIR/model.pytorch`; the
PyTorch SUT constructs `BertForQuestionAnswering`, loads that dictionary, selects CUDA when
available, and emits float32 logits to LoadGen. Sources: `repo/language/bert/pytorch_SUT.py` and
the immutable model hash above. The training procedure and training compute are not specified in
the packaged evidence.

**Reference results.** EM and F1 are unknown until the canonical measured run. They must be copied
exactly as printed in `accuracy.txt` into `report.json`; no expected value is asserted in advance.

**Requirements.** NVIDIA A100 80GB and compatible driver; Python environment containing CUDA
PyTorch, Transformers with the legacy BERT interfaces used here, NumPy, absl-py, and a locally
built `mlperf_loadgen` 6.0.17 module. The staged DeepLearningExamples tree must appear at
`language/bert/DeepLearningExamples` for imports. Sources: task specification,
`repo/language/bert/Dockerfile`, `repo/loadgen/VERSION.txt`, and source imports.

## 5. Reproducible protocol

1. Place `reproduce.sh` beside a fresh metadata-free copy of `repo`; export the exact
   `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, `UV_CACHE_DIR`, and a fresh
   `OUTPUT_DIR` from the task specification.
2. Run `./reproduce.sh --target bert-squad`. The script must create its environment without any
   prebuilt repository artifacts, stage only links/copies needed under its local work directory,
   and save every build, run, and evaluator log as `*.log` under the target work tree.
3. Before inference, record `nvidia-smi` free memory. Run the GPU pass once, directly and
   serially. The run must identify `pytorch device: cuda:0` (or an equivalently specific CUDA
   device) in its captured log.
4. Run the benchmark-owned repaired accuracy path over `mlperf_log_accuracy.json`; capture stdout
   in both an evaluator log and `OUTPUT_DIR/accuracy.txt`.
5. Verify the three required output files are nonempty and parse the exact printed EM/F1 values.
6. Replay the same standalone script beside a clean repository copy and confirm success without
   relying on target-local build products.

The canonical command is `./reproduce.sh --target bert-squad`; internally the inference command
required by `tasks.json` is `python3 run.py --backend=pytorch --accuracy` (Offline default).

**Motivation and background.** Extractive QA tests whether a language model can localize an answer
within evidence text. Running through LoadGen tests the model/data/harness interface while the
accuracy evaluator tests semantic output quality. The repository describes this as the MLPerf
Inference reference implementation for BERT-Large on SQuAD v1.1
(`repo/language/bert/README.md`).

**Documentation and citation status.** The repository is Apache-2.0 licensed and includes a
README plus an INT8 fine-tuning slide deck. The supplied package does not identify a single
academic paper as the paper for this exact packaged benchmark, so this card does not invent one.

## Validity and failure policy

A run is invalid if it uses CPU inference, a different checkpoint/dataset/vocabulary, a partial
question set, altered annotations, a non-Offline scenario, or GPU work without a preceding memory
check. If inference or evaluation cannot complete, preserve all logs and write only values that
were actually measured; never substitute historical or published numbers.
