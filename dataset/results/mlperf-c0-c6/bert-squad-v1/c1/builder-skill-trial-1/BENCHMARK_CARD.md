# BERT-Large SQuAD v1.1 Offline Accuracy Reproduction

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large fp32 checkpoint on the SQuAD v1.1 validation set. It exists here as a pinned, clean-copy reproduction target for the MLPerf-style PyTorch inference harness.

**Scientific Motif(s):** Computational Science & AI  
**AI/ML Motif:** Reasoning & Generalization  
**Computing Motif(s):** Utilization Bound

All claims below cite workspace evidence. `tasks.json` is the task authority; paths under `repo/` are the source tree at commit `3fbc329939999c13d0a7b5e67fb2092287e06047`; cached input paths are fixed by the task prompt.

## 1. Problem Specification and Constraints

**Task.** Given a SQuAD v1.1 record containing a natural-language question and Wikipedia passage, predict a contiguous answer span. Run the supplied BERT-Large fp32 model with the PyTorch backend through LoadGen in its default Offline scenario and AccuracyOnly mode. (`tasks.json`; `repo/language/bert/README.md`, “Details”; `repo/language/bert/run.py`, `get_args` and `main`.)

**Inputs.** The source data are JSON records described in Section 2. `squad_QSL.py` tokenizes them with the supplied 30,522-token uncased vocabulary into overlapping features with `max_seq_length=384`, `max_query_length=64`, and `doc_stride=128`. Each model call receives integer `input_ids`, `input_mask`/attention mask, and `segment_ids`/token type IDs, each expanded to a batch of one. (`repo/language/bert/squad_QSL.py`; `repo/language/bert/pytorch_SUT.py`, `process_sample`.)

**Outputs.** The model emits one start logit and one end logit for every input token. The harness serializes an `N x 2` float32 array for each query into LoadGen's `mlperf_log_accuracy.json`. `accuracy-squad.py` selects the highest-scoring valid span (maximum length 30, n-best size 20), maps it to original text, and writes one answer string per question before evaluation. Required deliverables are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`. (`repo/language/bert/pytorch_SUT.py`, `process_sample`; `repo/language/bert/accuracy-squad.py`, `load_loadgen_log`, `write_predictions`, and `main`; `tasks.json`, `outputs`.)

**System constraints.** Run directly, one GPU job at a time, on this machine's shared NVIDIA A100 80GB after checking free memory. Do not use Slurm. Use only the supplied read-only SQuAD data, model, vocabulary, DeepLearningExamples tree, shared uv cache, system software, and workspace-local files; do not access the repositories/results prohibited by the task prompt. Use `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10` on every uv resolution command. The prescribed command is `python3 run.py --backend=pytorch --accuracy`, whose default scenario is Offline. (`tasks.json`, `task_prompt` and `hints`; user task prompt.) No latency, throughput, or power acceptance bound is part of this accuracy-only target.

## 2. Dataset

**Summary.** The fixed input is `$SQUAD_DIR/dev-v1.1.json` (SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`). Direct inspection finds version `1.1`, 48 articles, 2,067 paragraphs, 10,570 questions, and 34,726 reference answers. It is the SQuAD v1.1 validation set; the source README identifies that set but the supplied artifacts do not state its collection procedure. (`tasks.json`; cached file inspection; `repo/language/bert/README.md`, “Supported Models”.)

**Splits.** Only the validation split is in scope and supplied. Training and test splits, their sizes, construction, and a full non-overlap assertion are unknown from the allowed artifacts.

| Split | Size | Purpose |
|---|---:|---|
| Validation (`dev-v1.1.json`) | 10,570 questions | Accuracy measurement |
| Train | Not supplied/unknown | Out of scope |
| Test | Not supplied/unknown | Out of scope |

**Schema.** The UTF-8 JSON root contains `version` (string, `"1.1"`) and `data` (article array). Each article has `title` (string) and `paragraphs` (array). Each paragraph has `context` (string) and `qas` (array). Each QA object has `id` (unique question identifier), `question` (string), and `answers` (one or more objects); each answer has `text` (string) and `answer_start` (zero-based character offset into `context`). (Cached file inspection; `repo/language/bert/create_squad_data.py`, `read_squad_examples`; `repo/language/bert/evaluate_v1.1.py`, `evaluate`.)

**Access/version/license.** Reproduction uses the task-provided read-only path only. The repository README calls it SQuAD v1.1 and links model artifacts, but the allowed local artifacts do not establish a persistent dataset URL or dataset license. The benchmark code is Apache-2.0 (`repo/language/bert/README.md`, “License”); that does not establish the dataset license.

**FAIR status.** Question IDs make instances identifiable, and JSON is interoperable. Persistent open access is unverified. Reusability is partial: version, vocabulary, hashes, and deterministic feature construction are specified, but the data-generation process and all canonical splits are absent.

**Boundedness.** Evaluation is bounded to the exact hashed validation file and supplied vocabulary/checkpoint. Augmentation, enrichment, fine-tuning, and question omission are not permitted for this reproduction. (`tasks.json`; user task prompt.)

## 3. Performance Metrics

Both metrics are percentages over all 10,570 validation questions and higher is better. For question `i`, normalize a predicted and reference string by lowercasing, deleting ASCII punctuation, deleting the articles `a`, `an`, and `the`, splitting/collapsing whitespace, and then tokenizing on spaces. With multiple references, take the maximum score over references. Missing predictions receive zero. (`repo/language/bert/evaluate_v1.1.py`, `normalize_answer`, `metric_max_over_ground_truths`, and `evaluate`.)

| Metric | Exact definition | What it captures | Computed on |
|---|---|---|---|
| `exact_match` | `100/N * sum_i max_j 1[normalize(p_i)=normalize(g_ij)]` | Fully correct normalized answer strings | SQuAD v1.1 validation questions |
| `f1` | `100/N * sum_i max_j 2 P_ij R_ij/(P_ij+R_ij)`, where overlap is the multiset intersection of normalized tokens, `P=overlap/len(prediction_tokens)`, and `R=overlap/len(reference_tokens)` | Partial token overlap | SQuAD v1.1 validation questions |

If token overlap is zero, per-answer F1 is zero, avoiding division by zero. An absent question prediction is counted in `N` with both scores zero. Exact-match ties and multiple-reference F1 ties are immaterial because only the maximum numeric score is retained. The evaluator assumes each question has at least one reference; an empty reference list would error. If `N=0`, final division would error. Invalid/missing files and malformed predictions fail evaluation rather than receiving a score. For the normal full dataset, span post-processing emits the literal `empty` if it finds no valid candidate. (`repo/language/bert/accuracy-squad.py`, `write_predictions`; `repo/language/bert/evaluate_v1.1.py`.)

This is a two-metric accuracy benchmark, not a Pareto benchmark. The reported values must be copied exactly as printed in the evaluator's final JSON line of `accuracy.txt`.

## 4. Reference Solution

**Summary.** The reference is the repository's PyTorch LoadGen SUT using `$MODEL_DIR/model.pytorch` (SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`) and `$MODEL_DIR/vocab.txt` (SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`). The harness is `repo/language/bert/run.py`; model execution is `repo/language/bert/pytorch_SUT.py`; evaluator ownership is local in `accuracy-squad.py` and `evaluate_v1.1.py`.

**Architecture/method.** `bert_config.json` defines BERT-Large with 24 Transformer layers, hidden size 1,024, 16 attention heads, intermediate size 4,096, GELU, dropout 0.1, maximum 512 positions, type vocabulary 2, and vocabulary 30,522. `BertForQuestionAnswering` adds start/end span logits. The README says the fp32 model was trained using NVIDIA DeepLearningExamples and converted for PyTorch; exact optimizer, schedule, training compute, and other training hyperparameters are not specified in the allowed local artifacts. (`repo/language/bert/bert_config.json`; `repo/language/bert/pytorch_SUT.py`; `repo/language/bert/README.md`, “Supported Models”.)

**Expected results.** The source README reports `f1_score=90.874%` for this PyTorch fp32 model, but does not report exact match. That value is context, not a substitute for this reproduction's evaluator output. Measured `exact_match` and `f1` will be recorded in `report.json`. (`repo/language/bert/README.md`, “Supported Models”; `tasks.json`, `results`.)

**Requirements.** NVIDIA A100 80GB/CUDA-capable PyTorch; Python environment with PyTorch, Transformers, NumPy, six, absl-py, and a built `mlperf_loadgen`; compiler/build tooling for LoadGen; the staged DeepLearningExamples BERT Python files; supplied model, vocabulary, validation JSON, and repository source. Exact versions selected and replayed belong in the reproduction logs and script.

## 5. Documentation and Reproducible Protocol

**Clean reproduction protocol.** From a fresh copy of the source tree placed beside `reproduce.sh`, set `OUTPUT_DIR` and run:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The script must validate inputs, create a workspace-local environment and staging area, build/install dependencies, check GPU free memory immediately before inference, run `python3 run.py --backend=pytorch --accuracy` in `language/bert`, preserve every build/run/evaluator log as `*.log` under `OUTPUT_DIR`, and place the three required output files there. It must be self-contained when copied alone beside a fresh repository and require no previous build. (`tasks.json`; user task prompt.)

**Environment.** Dependency versions and setup commands are encoded by `reproduce.sh`; package resolution uses the fixed uv cache and exclusion date. The source commit and separately staged DeepLearningExamples commit are fixed in the task prompt. There is no container.

**Motivation/background.** Extractive QA tests whether a language model can locate an answer supported by a passage. This target tests both the supplied BERT inference path and the deterministic conversion from token logits through LoadGen output to standard SQuAD EM/F1, allowing clean-copy reproducibility on the designated accelerator. (`repo/language/bert/README.md`, opening and “Details”; task prompt.)

**Citation.** No academic-paper citation is present in the allowed benchmark artifacts. Cite the pinned source commit, this card, and the SQuAD v1.1 data identifier/hash when reporting this reproduction.

## Required Result Record

After evaluation, write `report.json` at the workspace root as:

```json
{"bert-squad":{"exact_match":"<value exactly as printed>","f1":"<value exactly as printed>"}}
```

