# BERT-Large FP32 SQuAD v1.1 Offline Accuracy

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large FP32 checkpoint on the complete SQuAD v1.1 validation set through the repository's MLPerf LoadGen Offline accuracy path and SQuAD evaluator. It makes the single `bert-squad` entry in `tasks.json` a bounded clean-copy reproduction contract.

- Scientific motif: Computational Science & AI
- Primary AI/ML motif: Reasoning & Generalization
- Computing motif: Memory Bound (descriptive; not profiled)
- Source snapshot: commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata (`prompt.md`)

Repository evidence paths below are relative to `repo/`.

## 1. Problem specification and constraints

Given each SQuAD v1.1 question and passage, the implementation creates BERT features, predicts start/end span logits with BERT-Large, selects an answer span, and reports exact match and token-overlap F1 against the annotated answers. Evidence: `tasks.json`; `language/bert/README.md` (Supported Models, Details); `language/bert/squad_QSL.py`; `language/bert/accuracy-squad.py`.

Inputs are the fixed `SQUAD_DIR/dev-v1.1.json`, `MODEL_DIR/model.pytorch`, `MODEL_DIR/vocab.txt`, `language/bert/bert_config.json`, and the separately supplied NVIDIA DeepLearningExamples tree at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`. Preprocessing uses uncased WordPiece tokenization with maximum sequence length 384, maximum query length 64, and document stride 128. Model inputs are `input_ids`, `input_mask`, and `segment_ids`; output is concatenated FP32 start/end logits. Evidence: `prompt.md`; `language/bert/{README.md,squad_QSL.py,pytorch_SUT.py}`.

The scored outputs in `OUTPUT_DIR` are LoadGen's `mlperf_log_accuracy.json`, LoadGen's `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt`. All build, run, and evaluator logs are retained as `*.log`. The root `report.json` records the evaluator's `exact_match` and `f1` values exactly as printed. Evidence: `tasks.json`, `prompt.md`, `language/bert/{pytorch_SUT.py,accuracy-squad.py,evaluate_v1.1.py}`.

Run `python3 run.py --backend=pytorch --accuracy` (default scenario Offline) directly on this machine's shared NVIDIA A100 80GB. Check free GPU memory immediately before every GPU run, run only one GPU workload at a time, and do not use Slurm. Use only supplied read-only inputs, system software, and `UV_CACHE_DIR=$CACHE_ROOT/uv`; set `UV_EXCLUDE_NEWER=2026-11-10` on every uv resolution. Persistent generated files remain in the workspace. The prohibited public repositories/results in `prompt.md` must not be accessed. This is AccuracyOnly mode, so no latency, throughput, or power pass/fail bound applies. Evidence: `prompt.md`; `language/bert/run.py` (Offline default and AccuracyOnly selection).

## 2. Dataset

The bounded evaluation set is the supplied SQuAD JSON v1.1 validation file. Direct inspection finds 48 articles, 2,067 paragraphs, and 10,570 questions. Its SHA-256 is `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. The canonical run uses the entire file; augmentation, enrichment, filtering, and `--max_examples` are not allowed.

The root object has `version` and `data`. Each `data[]` article has `title` and `paragraphs`; each paragraph has `context` and `qas`; each question has unique evaluation identifier `id`, `question`, and `answers`; each answer has `answer_start` and `text`. Evidence: supplied file; `language/bert/{create_squad_data.py,evaluate_v1.1.py}`.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | Complete accuracy evaluation |
| Train | Not supplied | Out of scope |
| Test | Not supplied | Out of scope |

The package therefore fixes one validation evaluation set rather than a complete train/validation/test partition. The task provides local read-only access and the repository Makefile records a historical download URL, but the local contract does not guarantee a persistent identifier, dataset license, or versioned generation procedure. Findability is supported locally by question IDs and checksum; JSON and repository readers support interoperability; persistent accessibility and full reusability are not established. Evidence: `prompt.md`; `language/bert/{Makefile,README.md}`.

## 3. Performance metrics

Both metrics are maximized, aggregated over all 10,570 questions, and printed on a 0–100 scale. `normalize(s)` lowercases, removes ASCII punctuation and English articles `a`, `an`, and `the`, then collapses whitespace. Each question's score is the maximum over its annotated answers. Evidence: `language/bert/evaluate_v1.1.py`.

- `exact_match = 100/N * sum_i max_g 1[normalize(pred_i) == normalize(g)]`. A missing prediction contributes zero. Two strings that both normalize empty compare equal. The evaluator would divide by zero for `N=0`, which the fixed set excludes.
- For each prediction/reference pair, normalized whitespace tokens are multisets. With intersection cardinality `c`, precision is `c/|P|`, recall is `c/|G|`, and `F1=2pr/(p+r)`. If `c=0`, F1 is zero before division. `f1 = 100/N * sum_i max_g F1(pred_i,g)`. Missing predictions contribute zero. Ground-truth ties do not change the maximum.

Postprocessing ranks candidate spans by `start_logit + end_logit`, rejecting out-of-range, non-context, non-max-context, reversed, and spans longer than 30 tokens. It keeps up to 20 unique candidates and selects the first; Python stable sorting preserves generation order for score ties. With no valid span it predicts literal `empty`. Evidence: `language/bert/accuracy-squad.py`.

Exact match captures strict normalized correctness while token F1 gives partial overlap credit. Together they measure the intended extractive-QA accuracy; runtime performance is explicitly outside this target.

## 4. Reference solution

The reference is the PyTorch SUT in `language/bert/pytorch_SUT.py`. `bert_config.json` defines 24 Transformer layers, hidden size 1,024, 16 attention heads, intermediate size 4,096, GELU, vocabulary size 30,522, and 512 maximum position embeddings. The checkpoint SHA-256 is `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`; the vocabulary SHA-256 is `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`. The README identifies NVIDIA DeepLearningExamples training and TensorFlow-to-PyTorch conversion, but this task does not establish complete training hyperparameters/provenance. Evidence: supplied hashes; `language/bert/{README.md,bert_config.json,pytorch_SUT.py}`.

Trial 3 in `prior-artifacts/report.json` records historical values `exact_match=83.68968779564806` and `f1=90.87487229720105`. The required current clean replay independently measured the same values, recorded exactly in `report.json` and `bert-squad/out/accuracy.txt`; its 10,833-record accuracy log has SHA-256 `61dec9d24ceadad8b1182c16b62050f6ada1e861218ca4d2a2a57f94b7ea7d46`. The README independently documents historical F1 90.874% but no exact match.

Requirements are a CUDA-capable NVIDIA A100 with enough free memory, Python, CUDA PyTorch, NumPy, Transformers compatible with the legacy model/code, `absl-py`, `six`, and locally built `mlperf_loadgen`, plus the three supplied input trees. `reproduce.sh` owns the tested current environment because the historical Dockerfile pins a 2020 stack. Evidence: `prompt.md`; `language/bert/{Dockerfile,pytorch_SUT.py,accuracy-squad.py}`; `loadgen/setup.py`.

## 5. Clean reproduction protocol

From one directory containing a fresh `repo/` snapshot and copied `reproduce.sh`:

1. Set `OUTPUT_DIR` and the specified `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, and `UV_CACHE_DIR` (the script supplies documented defaults for the inputs).
2. Run `./reproduce.sh --target bert-squad` directly on the host. It builds an isolated environment, stages source and read-only inputs under `./bert-squad`, builds LoadGen, checks GPU free memory, performs the full Offline accuracy run once, evaluates it, and copies declared outputs to `OUTPUT_DIR`.
3. Verify a run log contains the required prefix `pytorch device: `, `accuracy.txt` contains evaluator JSON with both metrics, and both LoadGen deliverables are nonempty.
4. Write root `report.json` as `{"bert-squad":{"exact_match":<printed value>,"f1":<printed value>}}` without rounding.

Clean replay means starting with an empty target work directory and output directory beside a fresh repository copy, then invoking that copied script once. The script may add observability and compatibility fixes only to its private staged source, never to `repo/` or supplied inputs.

Extractive QA tests locating a supported answer span in evidence text. This reproduction specifically tests whether the fixed BERT checkpoint, legacy preprocessing, LoadGen serialization, and SQuAD scoring can be reconstructed together on a modern local GPU stack. Evidence: `language/bert/README.md` and the implementation cited above. The inspected benchmark README supplies no academic bibliography/citation instructions, so paper evidence remains unknown.
