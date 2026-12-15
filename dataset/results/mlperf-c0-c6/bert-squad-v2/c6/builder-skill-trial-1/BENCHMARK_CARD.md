# BERT-Large FP32 on SQuAD v1.1 (MLPerf Offline Accuracy)

This benchmark measures extractive question-answering accuracy for a BERT-Large FP32 checkpoint on the SQuAD v1.1 validation set, using the pinned MLPerf LoadGen harness and the repository-owned SQuAD evaluator. It exists here as the exact contract for reproducing target `bert-squad` from `tasks.json`.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Utilization Bound

All paths and commands below are relative to this workspace unless stated otherwise. Claims cite the local evidence used to define them; the user-supplied execution contract is cited as `tasks.json` / task prompt.

## 1. Problem specification and constraints

**Task.** Given a SQuAD v1.1 question and its associated text context, run the supplied BERT-Large extractive-QA checkpoint and produce the answer text span. The harness tokenizes each example into one or more features and emits concatenated start/end logits; post-processing chooses a span and maps it back to the original context (`repo/language/bert/README.md`, Details; `accuracy-squad.py`, `write_predictions`).

**Inputs.** The bounded input is `$SQUAD_DIR/dev-v1.1.json`; each QA item supplies `id`, `question`, and one or more reference `answers` inside an article/paragraph context. Tokenization uses `$MODEL_DIR/vocab.txt`, lower-casing, maximum sequence length 384, maximum query length 64, and document stride 128 (`squad_QSL.py`; `accuracy-squad.py`). The model weights are `$MODEL_DIR/model.pytorch` and architecture is `bert_config.json` (`pytorch_SUT.py`).

**Outputs.** LoadGen records one float32 array of paired start/end logits for every QSL feature in `mlperf_log_accuracy.json`. `accuracy-squad.py` converts those into one answer string keyed by question ID, then `evaluate_v1.1.py` prints one JSON object containing `exact_match` and `f1`. Required deliverables are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout as `accuracy.txt` (`tasks.json`; `run.py`; `accuracy-squad.py`).

**System constraints.** Use the machine's shared NVIDIA A100 80GB directly (no Slurm), check free memory immediately before GPU execution, and run only one GPU job at a time. Use the PyTorch backend, FP32 checkpoint, LoadGen AccuracyOnly mode, and default Offline scenario. The source is the tree identified as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`; the separately staged DeepLearningExamples source is commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`. Inputs are read-only. Dependency resolution must use `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10` (`tasks.json`; task prompt). No latency, throughput, or power acceptance threshold applies because this is an accuracy-only run (`run.py`, `settings.mode`).

## 2. Dataset

**Summary and split.** The sole evaluated split is SQuAD v1.1 validation, version field `1.1`: 48 articles, 2,067 paragraphs, 10,570 question IDs, and 34,726 reference answers, measured directly from `$SQUAD_DIR/dev-v1.1.json`. The source README identifies it as the SQuAD v1.1 validation set. Training and test data are outside this reproduction contract, so split non-overlap and split construction are unknown (`repo/language/bert/README.md`; staged dataset inspection).

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | All reported metrics |
| Train | Not supplied | Out of scope |
| Test | Not supplied | Out of scope |

**JSON schema.** Root fields are `version` (string) and `data` (array). Each article has `title` and `paragraphs`; each paragraph has `context` and `qas`; each QA has `id`, `question`, and `answers`; each answer has `text` and zero-based character offset `answer_start` (staged dataset inspection; `evaluate_v1.1.py`). The unique question `id` is the evaluator key.

**Access, provenance, and FAIR status.** This run accesses the read-only staged file at `$CACHE_ROOT/bert-squad/data/dev-v1.1.json`. The Makefile documents its original download endpoint, and preprocessing is implemented in `create_squad_data.py` plus the pinned DeepLearningExamples tokenizer. The local artifacts do not state a dataset license, checksum, persistent version identifier, or prove split non-overlap. Thus IDs and schema are documented and JSON is interoperable, but full FAIR accessibility/reusability and canonical split evidence remain unknown (`repo/language/bert/Makefile`; `create_squad_data.py`; staged dataset).

**Boundedness.** No augmentation, enrichment, alternate questions, references, weights, or vocabulary are permitted. Only the staged validation JSON, weights, vocabulary, and pinned tokenizer source form the target (`tasks.json`; task prompt).

## 3. Performance metrics

Both metrics are macro averages over all 10,570 questions and are reported as percentages in `[0,100]`. For each string, normalization lowercases, removes ASCII punctuation, removes the articles `a`, `an`, and `the`, collapses whitespace, then tokenizes on spaces (`evaluate_v1.1.py`, `normalize_answer`).

Let `N(x)` be that normalization. For question `i`, prediction `p_i`, and reference answers `G_i`:

- `exact_match = 100 / n * sum_i max_{g in G_i} 1[N(p_i)=N(g)]`.
- For one reference, let prediction/reference token multisets have overlap count `c`. If `c=0`, F1 is 0. Otherwise precision is `c/|N(p_i)|`, recall is `c/|N(g)|`, and span F1 is `2PR/(P+R)`. Then `f1 = 100 / n * sum_i max_{g in G_i} F1(p_i,g)`.

Missing question IDs receive zero. Multiple references use the maximum score, so ties have no special effect. The postprocessor rejects out-of-range tokens, tokens outside the original-context map, non-max-context starts, reversed spans, and spans over 30 tokens. If no valid span remains it predicts the literal `empty`. Invalid LoadGen payload shapes or an empty reference list fail evaluation rather than receive an invented score (`accuracy-squad.py`; `evaluate_v1.1.py`). Both metrics directly capture answer-string correctness; neither performance throughput nor latency is a reported metric.

## 4. Reference solution

**Method.** The reference is BERT-Large uncased for question answering: 24 Transformer layers, hidden size 1024, intermediate size 4096, 16 attention heads, 512 maximum positions, vocabulary size 30,522, GELU activation, and dropout probabilities 0.1. `BertForQuestionAnswering` adds start/end span logits. It loads the supplied FP32 state dict, moves parameters to CUDA when available, switches to evaluation mode, and performs batch-size-one inference without gradients (`bert_config.json`; `pytorch_SUT.py`). The README says the checkpoint was trained with NVIDIA DeepLearningExamples and converted to PyTorch; complete training hyperparameters and compute are not specified in the pinned local documentation (`README.md`).

**Expected reference.** The source README lists PyTorch FP32 F1 as 90.874%. That is documentation evidence, not the measured result for this reproduction. Exact match is not stated. Canonical measured values are written to `report.json` only after clean execution (`README.md`, Supported Models; `tasks.json`).

**Requirements.** NVIDIA A100 80GB, CUDA-capable PyTorch, MLPerf LoadGen Python bindings compiled from `repo/loadgen`, Transformers compatible with the legacy checkpoint/source, NumPy, absl, six, and the separately staged DeepLearningExamples tokenizer. Exact resolved versions used by `reproduce.sh` must be preserved in build logs. The historical Dockerfile pins torch 1.4.0, transformers 2.4.0, NumPy 1.18.0, and tokenization 1.0.7, but these versions are not assumed compatible with the current host Python (`Dockerfile`; task prompt).

## 5. Reproducible protocol

From a fresh copy of `repo` placed beside `reproduce.sh`, set `OUTPUT_DIR` and run:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The script must build a private environment and LoadGen, stage repository and read-only inputs into `./bert-squad`, record all build/run/evaluator logs as `*.log` under the target directory, query `nvidia-smi` just before the run, execute `python3 run.py --backend=pytorch --accuracy` in Offline mode, preserve the required LoadGen logs, run `accuracy-squad.py`, and save its stdout as `accuracy.txt` (`tasks.json`; task prompt). A successful replay contains the required prefix `pytorch device: ` in its logs and the evaluator's final JSON object exactly supplies the report values.

**Motivation and background.** Extractive QA requires selecting the answer span supported by a supplied passage; EM demands exact normalized agreement while F1 grants partial token overlap. This fixed harness/model/data contract allows a reproducible accuracy baseline for the MLPerf inference workload (`README.md`; evaluator implementation). No benchmark paper is included locally; the included PDF concerns INT8 fine-tuning, whereas this target is FP32.

## Acceptance contract

Success requires exit status zero; all three named outputs in `$OUTPUT_DIR`; nonempty LoadGen accuracy/detail logs; a logged `pytorch device: cuda:0` (or equivalent CUDA parameter device); and an `accuracy.txt` final JSON object from the supplied evaluator. `report.json` maps `bert-squad` to the `exact_match` and `f1` values exactly as printed. There is no tolerance-based comparison to the README's rounded F1.
