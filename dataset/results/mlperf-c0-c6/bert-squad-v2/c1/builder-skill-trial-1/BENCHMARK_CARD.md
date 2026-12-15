# BERT-Large SQuAD v1.1 Offline Accuracy Reproduction

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large fp32 checkpoint on the SQuAD v1.1 validation set. It is a pinned, clean-copy reproduction target for the MLPerf-style PyTorch inference harness.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Utilization Bound

`tasks.json` is the task authority. Paths under `repo/` are the source tree at commit `3fbc329939999c13d0a7b5e67fb2092287e06047`; cached input paths are fixed by the task prompt.

## 1. Problem specification and constraints

**Task.** Given a SQuAD v1.1 record containing a question and Wikipedia passage, predict a contiguous answer span. Run the supplied BERT-Large fp32 model with the PyTorch backend through LoadGen in its default Offline scenario and AccuracyOnly mode. (`tasks.json`; `repo/language/bert/README.md`, Commands; `repo/language/bert/run.py`, `get_args` and `main`.)

**Inputs.** `squad_QSL.py` tokenizes records with the supplied 30,522-token uncased vocabulary into overlapping features with `max_seq_length=384`, `max_query_length=64`, and `doc_stride=128`. Each model call receives integer input IDs, attention mask, and token-type IDs with batch size one. (`repo/language/bert/squad_QSL.py`; `repo/language/bert/pytorch_SUT.py`, `process_sample`.)

**Outputs.** The model emits start and end logits for every input token. The harness serializes an `N x 2` float32 array per query into LoadGen's `mlperf_log_accuracy.json`. `accuracy-squad.py` selects the highest-scoring valid span (maximum length 30, n-best size 20), maps it to original text, and evaluates one answer per question. Required deliverables are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`. (`repo/language/bert/pytorch_SUT.py`; `repo/language/bert/accuracy-squad.py`; `tasks.json`, `outputs`.)

**Constraints.** Run directly, one GPU job at a time, on this machine's shared NVIDIA A100 80GB after checking free memory. Do not use Slurm. Use only the supplied read-only inputs, shared uv cache, system software, and workspace-local files. Use `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command. The prescribed command is `python3 run.py --backend=pytorch --accuracy`; Offline is its default scenario. (`tasks.json`; user task prompt.) No latency, throughput, or power acceptance bound applies to this accuracy-only target.

## 2. Dataset

The fixed input is `$SQUAD_DIR/dev-v1.1.json`, SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. Direct inspection finds version `1.1`, 48 articles, 2,067 paragraphs, 10,570 uniquely identified questions, and 34,726 reference answers. (`tasks.json`; cached file inspection; `repo/language/bert/README.md`, Supported Models.)

Only the validation split is supplied and in scope. Training/test splits, their construction, and a full non-overlap assertion are unknown from allowed artifacts.

| Split | Size | Purpose |
|---|---:|---|
| Validation (`dev-v1.1.json`) | 10,570 questions | Accuracy measurement |
| Train/test | Unknown/not supplied | Out of scope |

The UTF-8 JSON root contains `version` and `data`. Each article has `title` and `paragraphs`; each paragraph has `context` and `qas`; each QA has unique `id`, `question`, and one or more `answers`; each answer has `text` and zero-based `answer_start`. (`repo/language/bert/create_squad_data.py`, `read_squad_examples`; `repo/language/bert/evaluate_v1.1.py`, `evaluate`.)

Reproduction uses the task-provided read-only path. Local evidence does not establish a persistent dataset URL or dataset license. IDs and the file hash make instances findable; JSON is interoperable. Reusability is partial because versioned preprocessing exists but collection/generation and all canonical splits are absent. Evaluation is bounded to this hashed validation file, vocabulary, and checkpoint; augmentation, enrichment, fine-tuning, or omission is not allowed.

## 3. Performance metrics

Both metrics are percentages over all 10,570 questions and higher is better. Normalize predicted and reference strings by lowercasing, deleting ASCII punctuation, removing the articles `a`, `an`, and `the`, and collapsing whitespace; tokenize on spaces. For multiple references, take the maximum score. Missing predictions score zero. (`repo/language/bert/evaluate_v1.1.py`.)

For question `i` and references `j`:

- `exact_match = 100/N * sum_i max_j 1[normalize(p_i) = normalize(g_ij)]`.
- `f1 = 100/N * sum_i max_j 2 P_ij R_ij / (P_ij + R_ij)`, where overlap is the multiset intersection of normalized tokens, `P=overlap/len(prediction_tokens)`, and `R=overlap/len(reference_tokens)`.

Zero token overlap yields F1 zero. Missing question predictions remain in the denominator with both scores zero. Ties are immaterial because only the maximum numeric value is retained. Empty reference lists or zero-question datasets would make the evaluator fail; malformed/missing files fail rather than receive a score. Span post-processing emits literal `empty` when no valid candidate exists. (`repo/language/bert/accuracy-squad.py`, `write_predictions`; `repo/language/bert/evaluate_v1.1.py`.)

This is a two-metric accuracy benchmark, not a Pareto benchmark. Report values exactly as printed in the evaluator's final JSON line.

## 4. Reference solution

The reference uses `$MODEL_DIR/model.pytorch` (SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`) and `$MODEL_DIR/vocab.txt` (SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`). The harness is `run.py`, execution is `pytorch_SUT.py`, and the benchmark-owned evaluators are `accuracy-squad.py` and `evaluate_v1.1.py`.

`bert_config.json` defines BERT-Large with 24 Transformer layers, hidden size 1,024, 16 attention heads, intermediate size 4,096, GELU, dropout 0.1, 512 maximum positions, type vocabulary 2, and vocabulary 30,522. `BertForQuestionAnswering` supplies start/end logits. Exact optimizer, schedule, training compute, and other training hyperparameters are not established locally. (`repo/language/bert/bert_config.json`; `pytorch_SUT.py`; `README.md`, Supported Models.)

The README reports `f1_score=90.874%` for the PyTorch fp32 model but no exact-match value; that is context, not this reproduction's result. Requirements are a CUDA-capable A100, Python with PyTorch, Transformers, NumPy, six, absl-py, and built `mlperf_loadgen`, compiler tooling, the staged DeepLearningExamples BERT files, and the supplied model/data/vocabulary.

## 5. Reproducible protocol

From a fresh source copy beside `reproduce.sh`:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The script validates inputs, builds a workspace-local environment and staging tree, checks GPU free memory immediately before inference, runs the prescribed command, preserves build/run/evaluator logs as `*.log` under `OUTPUT_DIR`, and writes the three required outputs. Dependency versions and setup are encoded by the script; source and DeepLearningExamples commits are fixed by the task prompt. There is no container.

Extractive QA tests whether a model can locate an answer supported by a passage. This target tests both the supplied BERT inference path and deterministic conversion from token logits through LoadGen output to standard SQuAD EM/F1. (`repo/language/bert/README.md`; task prompt.) No academic-paper citation is present in the allowed benchmark artifacts.

## Required result record

Write at workspace root:

```json
{"bert-squad":{"exact_match":"<value exactly as printed>","f1":"<value exactly as printed>"}}
```
