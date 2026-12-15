# BERT-Large FP32 SQuAD v1.1 Accuracy

This benchmark measures the extractive question-answering accuracy of the supplied PyTorch BERT-Large FP32 checkpoint on the complete SQuAD v1.1 validation set. It exists here as a fixed, locally reproducible MLPerf LoadGen accuracy workload rather than a throughput comparison.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Memory Bound

The controlling task specification is `tasks.json` entry `bert-squad`; repository sources below are relative to `repo/`. The source tree is the provided snapshot of commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (commit identity supplied by the task prompt; the tree has no Git metadata).

## 1. Problem specification and constraints

**Task.** Given a SQuAD v1.1 question and its associated context passage, tokenize them into fixed-length BERT features, run the supplied BERT-Large question-answering checkpoint, turn its start/end token logits into one answer span, and compare that text with all annotated answers (`tasks.json`; `language/bert/README.md`, “Details”; `language/bert/accuracy-squad.py`, `write_predictions`).

**Inputs.** The sole evaluation input is `$SQUAD_DIR/dev-v1.1.json`, SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. `squad_QSL.py` uses uncased WordPiece tokenization with `$MODEL_DIR/vocab.txt`, maximum sequence length 384, maximum question length 64, and document stride 128. Each model feature contains integer `input_ids`, `input_mask`, and `segment_ids`; the SUT adds batch dimension one (`language/bert/squad_QSL.py`; `language/bert/pytorch_SUT.py:90-109`).

**Outputs.** For each feature, the model emits float32 start and end logits, stacked as `[sequence_length, 2]` and serialized by LoadGen. The postprocessor selects a text span and produces a mapping from SQuAD question ID to answer string. The scored deliverables are exactly `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`; all are written to `OUTPUT_DIR` (`tasks.json`; `language/bert/pytorch_SUT.py:110-128`; `language/bert/accuracy-squad.py:416-524`).

**Fixed constraints.** Run `python3 run.py --backend=pytorch --accuracy` in the Offline scenario (its default), on this machine's NVIDIA A100 80GB GPU, directly rather than through Slurm. Check free GPU memory immediately before the run, run only one GPU workload from this session at a time, use the supplied FP32 `model.pytorch`, the complete validation set (no `--max_examples`), and the pinned separately staged DeepLearningExamples tree at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`. Package resolution must use only `UV_CACHE_DIR=$CACHE_ROOT/uv` and set `UV_EXCLUDE_NEWER=2026-11-10`. The required run log evidence is a line beginning `pytorch device: ` (`tasks.json` and task prompt). There is no accuracy threshold or performance metric in this target.

## 2. Dataset

**Summary and provenance.** The benchmark uses the provided SQuAD v1.1 development/validation JSON. Inspection of the supplied file finds version `1.1`, 48 articles, 2,067 paragraphs, 10,570 questions, and 34,726 annotated answer occurrences. The repository Makefile identifies the upstream SQuAD Explorer dataset path, and the README identifies it as the SQuAD v1.1 validation set (`language/bert/Makefile`, `download_data`; `language/bert/README.md`, “Supported Models”).

| Split | Size | Purpose |
|---|---:|---|
| Validation (`dev-v1.1.json`) | 10,570 questions | Complete accuracy evaluation |
| Train | Not supplied | Checkpoint training provenance is referenced by README, but training data is outside this target |
| Test | Not supplied | Not used by this target |

Only validation is in scope, so this package does not claim a complete canonical train/validation/test split or non-overlap verification.

**JSON schema.** Top level: `version` (string, expected `"1.1"`) and `data` (article array). Each article has `title` (string) and `paragraphs` (array). Each paragraph has `context` (string) and `qas` (array). Each QA object has `id` (unique question identifier string), `question` (string), and `answers` (one or more acceptable answer objects); each answer has `text` (string) and `answer_start` (zero-based character offset in `context`). This is evidenced by the supplied dataset and consumed by `language/bert/create_squad_data.py` and `language/bert/evaluate_v1.1.py`.

**Access and identity.** Reproduction uses only the read-only path `$CACHE_ROOT/bert-squad/data/dev-v1.1.json`; its digest above is the benchmark version identity. The snapshot's `language/bert/Makefile` documents a public HTTPS source. The source tree is Apache-2.0 (`language/bert/README.md`); the dataset license is not stated in the supplied benchmark artifacts and is therefore unknown here.

**FAIR assessment.** Question IDs and the fixed digest make instances findable; the Makefile documents an HTTPS source, making the data accessible. JSON plus explicit schema makes it interoperable. The digest, tokenizer/preprocessing code, and fixed feature parameters make this evaluation artifact reusable, though this card does not claim full training-data reproducibility.

**Boundedness.** No augmentation, enrichment, subset selection, or post-hoc curation is allowed. The evaluator must cover all 10,570 questions. Feature-window expansion is the canonical deterministic preprocessing, not dataset augmentation (`tasks.json`; `language/bert/squad_QSL.py`).

## 3. Performance metrics

Both metrics are percentages over all validation questions and higher is better. Before comparison, prediction and reference strings are lowercased, ASCII punctuation and articles `a`, `an`, `the` are removed, whitespace is collapsed, and the result is split on whitespace (`language/bert/evaluate_v1.1.py`, `normalize_answer`).

For question \(i\), predicted normalized token multiset \(P_i\), and one normalized ground-truth token multiset \(G_{ij}\):

- Exact match is \(EM_{ij}=1\) iff the normalized strings are identical, else 0.
- Let \(c=|P_i\cap G_{ij}|\) be the multiset intersection size. If \(c=0\), \(F1_{ij}=0\). Otherwise precision is \(c/|P_i|\), recall is \(c/|G_{ij}|\), and \(F1_{ij}=2pr/(p+r)\).
- With multiple annotated answers, each per-question score is the maximum over annotations (ties have no special effect). The reported metrics are `exact_match = 100 * sum_i max_j EM_ij / N` and `f1 = 100 * sum_i max_j F1_ij / N`, with `N=10,570`.

An unanswered question contributes zero and remains in the denominator. An empty prediction/reference pair receives exact match 1 after normalization but F1 0 because the evaluator returns zero whenever the token overlap count is zero. A QA object with no ground truths would make `max()` fail, and an empty dataset would divide by zero; neither is valid under the supplied schema/data. Invalid model spans are discarded; if postprocessing finds no valid span it uses the literal prediction `empty` (`language/bert/accuracy-squad.py:254-350`; `language/bert/evaluate_v1.1.py`, `evaluate`).

These are the only optimization/comparison dimensions; Offline is a fixed execution scenario, not a scored throughput dimension in this target.

## 4. Reference solution

**Method.** The reference is `language/bert/pytorch_SUT.py` loading `$MODEL_DIR/model.pytorch` (SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`) into `BertForQuestionAnswering`. `bert_config.json` specifies 24 Transformer layers, hidden size 1,024, 16 attention heads, intermediate size 4,096, GELU activation, dropout 0.1, vocabulary 30,522, type vocabulary 2, and maximum 512 positions. Inference is evaluation-only under `torch.no_grad()` on `cuda:0` when CUDA is available. `accuracy-squad.py` considers the 20 best start/end indexes, rejects invalid/reversed/over-30-token spans, and selects by summed start/end logits (`language/bert/bert_config.json`; `language/bert/pytorch_SUT.py`; `language/bert/accuracy-squad.py`).

The README says the FP32 PyTorch checkpoint was converted from BERT-Large trained with NVIDIA DeepLearningExamples. Exact training hyperparameters and compute are not present in this snapshot, so they are explicitly unknown. The separately supplied DeepLearningExamples tree is needed for its `tokenization` import, not to retrain the checkpoint.

**Expected and measured results.** `language/bert/README.md` reports a historical reference F1 of 90.874% for this model/dataset. It does not state exact match. That number is context, not the reproduced result. The authoritative measured `exact_match` and `f1` are the JSON values printed in `accuracy.txt` by the clean reproduction and copied exactly into `report.json`.

**Requirements.** NVIDIA A100 80GB and its installed CUDA-capable driver; Linux, Python 3, a CUDA PyTorch build, NumPy, Transformers compatible with this legacy loader, Abseil, six, pybind11/build tooling for `mlperf_loadgen`, the supplied data/model/vocabulary, the pinned DeepLearningExamples tree, and enough disk for the 1.3 GiB checkpoint plus logs/features. Exact resolved versions are recorded by `reproduce.sh` in build logs.

## 5. Documentation and reproducible protocol

From a clean copy of the source snapshot placed beside `reproduce.sh`:

1. Export the task-provided `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, `UV_CACHE_DIR=$CACHE_ROOT/uv`, and a writable absolute `OUTPUT_DIR`. Do not alter the four read-only input trees.
2. Run `./reproduce.sh --target bert-squad`. The wrapper validates inputs, creates all work under `./bert-squad`, resolves/builds the isolated environment from the shared UV cache with `UV_EXCLUDE_NEWER=2026-11-10`, stages the repository and DeepLearningExamples content, and preprocesses features.
3. Immediately before GPU inference the wrapper records `nvidia-smi` free-memory state, refuses an unusable GPU, then runs the sole GPU workload directly. It records build, run, and evaluator output as `*.log` files under `OUTPUT_DIR`.
4. Verify `OUTPUT_DIR/mlperf_log_accuracy.json`, `OUTPUT_DIR/mlperf_log_detail.txt`, and `OUTPUT_DIR/accuracy.txt` exist; verify the run log contains `pytorch device: cuda:0`; parse the final JSON object from `accuracy.txt` without rounding or reformatting its values.

The clean-replay deliverable is the standalone `reproduce.sh`; `tasks.json` defines its target/output contract. The benchmark-owned evaluator is the pinned `language/bert/accuracy-squad.py` calling `language/bert/evaluate_v1.1.py`.

**Motivation and audience.** Extractive QA evaluates whether a language model can locate an answer span grounded in supplied text. This target gives ML practitioners and systems researchers a stable full-dataset correctness check for the BERT inference path before comparing implementations or performance.

**Citation.** The repository documentation identifies this as the MLPerf Inference BERT-Large SQuAD v1.1 reference implementation and links its model/data provenance (`language/bert/README.md`). No academic-paper citation metadata is included in the supplied snapshot; that remains unknown for this self-contained contract.

