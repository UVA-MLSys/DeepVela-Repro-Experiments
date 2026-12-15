# BERT-Large FP32 SQuAD v1.1 Offline Accuracy

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large FP32 checkpoint on the complete SQuAD v1.1 validation set, using the repository's MLPerf LoadGen Offline accuracy path and SQuAD evaluator. It exists to make the one target in `tasks.json` a bounded, clean-copy reproduction contract.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Memory Bound (inference is constrained to the named local GPU, but memory traffic was not profiled)

All repository paths below are relative to `repo/`. The source snapshot is commit `3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata, as specified by the task prompt.

## 1. Problem specification and constraints

**Task.** Given each SQuAD v1.1 question and its associated passage, tokenize it into BERT features, run BERT-Large for start/end span logits, select an answer span, and report exact match and token-overlap F1 against the annotated answers. Evidence: `language/bert/README.md` (Supported Models, Details), `language/bert/squad_QSL.py`, `language/bert/accuracy-squad.py`, and `tasks.json`.

**Inputs.** `SQUAD_DIR/dev-v1.1.json` is SQuAD JSON v1.1. `squad_QSL.py` uses uncased WordPiece tokenization with `max_seq_length=384`, `max_query_length=64`, and `doc_stride=128`; model tensors are `input_ids`, `input_mask`, and `segment_ids`. The fixed model inputs are `MODEL_DIR/model.pytorch`, `MODEL_DIR/vocab.txt`, and `language/bert/bert_config.json`. The separately supplied DeepLearningExamples snapshot at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd` provides `tokenization.py`. Evidence: task prompt; `language/bert/{README.md,squad_QSL.py,pytorch_SUT.py,bert_config.json}`.

**Outputs.** For every generated feature, the model emits FP32 start and end logits. LoadGen serializes the concatenated logits in `mlperf_log_accuracy.json`; `accuracy-squad.py` reconstructs answers and invokes `evaluate_v1.1.py`. The scored deliverables are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`. `report.json` records the two values exactly as printed. Evidence: `tasks.json`; `language/bert/{pytorch_SUT.py,accuracy-squad.py,evaluate_v1.1.py}`.

**Constraints.** Run `python3 run.py --backend=pytorch --accuracy`, whose default scenario is Offline, directly on this machine's shared NVIDIA A100 80GB GPU. Check free GPU memory immediately before the run; execute only one GPU run at a time. Do not use Slurm. Use only the supplied read-only input trees, system software, and `UV_CACHE_DIR`; all persistent created files remain under this workspace. Set `UV_EXCLUDE_NEWER=2026-11-10` for every `uv` resolution. The source inputs must not be modified. The prohibited MLCommons repositories/results listed in the task prompt must not be accessed. No latency, throughput, or power pass/fail bound applies because this is AccuracyOnly mode. Evidence: task prompt; `language/bert/run.py` (`AccuracyOnly`, Offline default).

## 2. Dataset

**Summary and bounded evaluation set.** The supplied `dev-v1.1.json` has version `1.1`, 48 articles, 2,067 paragraphs, and 10,570 questions. Its SHA-256 is `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9` (4,854,279 bytes). Only this immutable validation file is in scope; augmentation, enrichment, filtering, and `--max_examples` are forbidden for the canonical run. Evidence: direct inspection of the supplied file; `language/bert/README.md` identifies the SQuAD v1.1 validation set.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | Complete accuracy evaluation |
| Train | Not supplied | Out of scope; checkpoint is pre-trained/fine-tuned |
| Test | Not supplied | Out of scope |

The benchmark package therefore does not establish a canonical train/validation/test partition; it establishes one fixed validation evaluation set.

**JSON schema.** The root contains `version` and `data`. Each `data[]` article has `title` and `paragraphs`; each paragraph has `context` and `qas`; each question record has `id`, `question`, and `answers`; each answer has character offset `answer_start` and string `text`. Question `id` is the evaluation identifier. Evidence: direct schema inspection and `language/bert/{create_squad_data.py,evaluate_v1.1.py}`.

**Access/provenance.** The task supplies the file read-only at `SQUAD_DIR`. The repository Makefile documents the historical SQuAD Explorer download location; `README.md` identifies SQuAD v1.1. The supplied file is checksum-bounded above. The local task does not state the dataset license, a persistent identifier, or a versioned generation procedure, so those remain unknown. Evidence: task prompt; `language/bert/{Makefile,README.md}`.

**FAIR assessment.** Findable: yes within the bounded package by question ID and checksum. Accessible: no persistent/open protocol is guaranteed by this task. Interoperable: yes, documented JSON read by repository code. Reusable: partially—preprocessing code exists, but dataset generation/versioning and license are not fully documented. This assessment is descriptive; the scored checklist is in `rubric.yaml`.

## 3. Performance metrics

Both metrics are maximized, computed over all 10,570 questions, and printed on a 0–100 scale. Text normalization lowercases, removes ASCII punctuation and the English articles `a`, `an`, `the`, then collapses whitespace. For multiple annotated answers, the per-question maximum over ground truths is used. Evidence: `language/bert/evaluate_v1.1.py`.

| Metric | Exact definition | Edge behavior |
|---|---|---|
| `exact_match` | `100 * sum_i max_g 1[normalize(pred_i) = normalize(g)] / N` | A missing prediction contributes 0. Equality after normalization counts, including two normalized empty strings. With `N=0`, the repository evaluator would divide by zero; this cannot occur for the fixed set. |
| `f1` | For each prediction/ground-truth pair, form normalized whitespace-token multisets. Let `c` be multiset-intersection size, precision `c/|P|`, recall `c/|G|`, and harmonic mean `2pr/(p+r)`; take the maximum ground-truth score, then `100 * sum_i score_i / N`. | If `c=0`, returns 0 before either division, including empty-token cases. A missing prediction contributes 0. Ties among ground truths do not affect the maximum value. |

The model-to-text postprocessor ranks candidate spans by `start_logit + end_logit`, rejects out-of-range, non-context, non-max-context, reversed, and over-30-token spans, takes up to 20 unique candidates, and selects the first. Python's stable sort preserves generation order on equal scores. If no valid span exists, it predicts literal `empty`. Evidence: `language/bert/accuracy-squad.py`.

This is an accuracy-only, two-metric benchmark, not a Pareto benchmark. Exact match measures strict normalized answer correctness; F1 gives partial credit for overlapping answer tokens. Together they capture the repository's intended extractive QA accuracy, not runtime performance.

## 4. Reference solution

**Method.** The reference is the repository PyTorch SUT loading a BERT-Large question-answering model. `bert_config.json` specifies 24 Transformer layers, hidden size 1,024, 16 attention heads, intermediate size 4,096, GELU, vocabulary size 30,522, and maximum position embeddings 512. The checkpoint is FP32 and has SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`; the vocabulary checksum is `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`. The repository README says the PyTorch model was trained with NVIDIA DeepLearningExamples and converted from the TensorFlow model, but the complete training provenance/hyperparameters are not established by this task. Evidence: `language/bert/{README.md,bert_config.json,pytorch_SUT.py}` and supplied input hashes.

**Reference results.** The clean replay measured `exact_match = 83.68968779564806` and `f1 = 90.87487229720105`; these are recorded exactly as printed in `report.json` and `bert-squad/out/accuracy.txt`. The 10,833-record LoadGen accuracy log has SHA-256 `61dec9d24ceadad8b1182c16b62050f6ada1e861218ca4d2a2a57f94b7ea7d46`. The repository README's historical F1 `90.874%` agrees with the measured result to three decimals; the README does not list exact match.

**Requirements.** NVIDIA A100 80GB with enough free memory, CUDA-capable PyTorch, Python, NumPy, Transformers compatible with the legacy checkpoint/code, `absl-py`, `six`, and a locally built `mlperf_loadgen`; plus the three supplied input trees. The historical Dockerfile pins Python packages from 2020 but is not directly suitable for the current host, so `reproduce.sh` owns the tested environment. Evidence: task prompt; `language/bert/{Dockerfile,pytorch_SUT.py,accuracy-squad.py}`; `loadgen/setup.py`.

## 5. Documentation and reproducible protocol

From a directory containing only a fresh `repo/` snapshot and the copied `reproduce.sh`:

1. Export the exact `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, `UV_CACHE_DIR`, and an absolute `OUTPUT_DIR` described by the task.
2. Run `./reproduce.sh --target bert-squad` directly on the host. The script creates all other persistent files beneath `./bert-squad`, stages the read-only inputs without changing them, builds an isolated environment and LoadGen, checks current GPU memory, runs the full Offline accuracy pass, runs the evaluator, and copies the three declared outputs to `OUTPUT_DIR` while retaining build/run/evaluator `.log` files there.
3. Verify `accuracy.txt` ends with a JSON object containing `exact_match` and `f1`, the run log contains `pytorch device: cuda:0`, and both LoadGen outputs are non-empty.
4. Record the two evaluator values in top-level `report.json` exactly as printed.

The command and output contract comes from `tasks.json`; implementation details are owned by `reproduce.sh`. Clean replay means deleting/moving `bert-squad`, using a fresh repository copy, and invoking the same copied script once with an empty `OUTPUT_DIR`.

**Motivation/background.** Extractive QA asks a model to locate an answer span in evidence text rather than generate arbitrary prose. This target tests whether the supplied BERT-Large checkpoint, preprocessing, LoadGen serialization, and official-style SQuAD scoring can be reconstructed together on modern local GPU software. Evidence: `language/bert/README.md` and implementation files cited above.

**Citation status.** The repository contains no benchmark bibliography or academic citation instructions in the inspected BERT README. BERT and SQuAD are identifiable by name, but a preferred paper citation is not asserted without evidence.

## Required artifacts

`OUTPUT_DIR` must contain `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, `accuracy.txt`, and every build/run/evaluator log as `*.log`. Workspace root must contain `report.json` as `{"bert-squad":{"exact_match":<exact printed numeric value>,"f1":<exact printed numeric value>}}`.
