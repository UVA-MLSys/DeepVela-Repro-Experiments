# BERT-Large fp32 SQuAD v1.1 Accuracy

This benchmark reproduces extractive question-answering accuracy for the supplied BERT-Large
fp32 checkpoint on the fixed SQuAD v1.1 validation set, including MLPerf LoadGen logging and the
repository-owned evaluator (`tasks.json`; `repo/language/bert/README.md`).

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** none; this contract measures accuracy rather than systems performance.

## 1. Problem and constraints

Given a natural-language question and Wikipedia passage, predict the contiguous passage span that
answers the question. Run `python3 run.py --backend=pytorch --accuracy`; `Offline` is the default
scenario and `--accuracy` selects LoadGen AccuracyOnly mode (`tasks.json`;
`repo/language/bert/run.py`, `get_args` and `main`).

The bounded input is read-only `$SQUAD_DIR/dev-v1.1.json`, tokenized with
`$MODEL_DIR/vocab.txt` using uncased BERT WordPiece tokenization, maximum sequence length 384,
maximum question length 64, and document stride 128. Network inputs are integer `input_ids`,
`input_mask`, and `segment_ids`; outputs are float32 start and end logits per token
(`repo/language/bert/squad_QSL.py`; `repo/language/bert/pytorch_SUT.py`). Post-processing considers
the 20 best start/end candidates and spans of at most 30 tokens
(`repo/language/bert/accuracy-squad.py`).

Required files in `OUTPUT_DIR` are (`tasks.json`):

- `mlperf_log_accuracy.json`: LoadGen accuracy records;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout, including the JSON result containing `exact_match` and `f1`.

Every build, run, and evaluator log must be retained as `*.log` in `./bert-squad`; the run log
must contain a line beginning `pytorch device: ` (`tasks.json`).

The GPU run must execute directly on this machine's shared NVIDIA A100 80 GB, never through
Slurm. Check free GPU memory immediately before the run, serialize GPU work, and alter only
processes started by this reproduction. Persistent work stays inside this workspace. Package
resolution must use only
`UV_CACHE_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv` and set
`UV_EXCLUDE_NEWER=2026-11-10`. The source snapshot is commit
`3fbc329939999c13d0a7b5e67fb2092287e06047`; the separately staged DeepLearningExamples snapshot
is commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd` (user task contract).

## 2. Dataset

`$SQUAD_DIR/dev-v1.1.json` identifies itself as version 1.1. Direct inspection shows 48 articles,
2,067 paragraphs, 10,570 questions, and 10,570 distinct question IDs. It is the sole supplied
split and is used only for validation/evaluation; training and test splits are not supplied.

The JSON root contains `version` and article array `data`. Each article contains `title` and
`paragraphs`; each paragraph contains source string `context` and array `qas`; each question has
unique string `id`, string `question`, and one or more `answers`; each answer has string `text`
and zero-based character offset `answer_start` (`dev-v1.1.json` inspection;
`repo/language/bert/create_squad_data.py`).

Instances are findable by unique question ID. JSON and the documented SQuAD record structure are
interoperable. Versioning and checked-in preprocessing (`create_squad_data.py`, `squad_QSL.py`)
support reuse of this exact staged artifact. The supplied artifacts do not establish a persistent
open dataset URI or license. A complete canonical train/validation/test split is absent.

The JSON, vocabulary, and checkpoint are immutable. Augmentation, enrichment, fine-tuning,
filtering, and `--max_examples` are prohibited for the reported result (user task contract;
`tasks.json`).

## 3. Metrics

`repo/language/bert/evaluate_v1.1.py`, called by `accuracy-squad.py`, evaluates all 10,570
questions. Define `N(s)` to lowercase, remove ASCII punctuation, remove articles `a`, `an`, and
`the`, and collapse whitespace. For prediction `p_i` and acceptable references `G_i`:

- `exact_match = 100/n * sum_i max_(g in G_i) 1[N(p_i) = N(g)]`.
- Tokenize normalized strings on whitespace. For a reference, let `c` be multiset token overlap,
  `P=c/|p|`, and `R=c/|g|`; F1 is `2PR/(P+R)`, or zero when `c=0`. Report
  `f1 = 100/n * sum_i max_(g in G_i) F1(p_i,g)`.

Higher is better for both; no combined score is defined. Missing predictions remain in the
denominator and score zero. Exact match considers two empty normalized strings equal, while F1
is zero for empty overlap. Multiple references use their maximum, so ties need no special rule.
Malformed JSON, missing schema fields, empty reference lists, or empty datasets fail evaluation
rather than receiving a score. NaN/Inf logits have no defined recovery and invalidate the run
(`repo/language/bert/evaluate_v1.1.py`).

## 4. Reference solution

The reference is the repository PyTorch SUT with staged `model.pytorch`. Its configuration has 24
Transformer layers, hidden size 1024, intermediate size 4096, 16 attention heads, vocabulary
30,522, maximum positions 512, GELU, and dropout 0.1 (`bert_config.json`). Evaluation uses
`eval()`, `torch.no_grad()`, and CUDA when available (`pytorch_SUT.py`). The README identifies the
checkpoint as BERT-Large trained with NVIDIA DeepLearningExamples and converted to PyTorch; the
conversion code and separately staged training source are available (`README.md`;
`bert_tf_to_pytorch.py`). The README reports fp32 PyTorch F1 of 90.874%. Prior-trial evidence in
`prior-artifacts/report.json` records exact match 83.68968779564806 and F1 90.87487229720105;
these are comparison evidence, not a substitute for the new measured run.

Requirements are an NVIDIA CUDA GPU and driver, Python, CUDA-enabled PyTorch, Transformers,
NumPy, absl-py, six, setuptools/pkg_resources, and a Python build of checked-in LoadGen. The
staged DeepLearningExamples tree must be made available at
`language/bert/DeepLearningExamples`. Historical container pins do not support the current
Python, so the reproducer owns a compatible explicit environment while preserving evaluator
semantics (`repo/language/bert/Dockerfile`).

## 5. Reproduction protocol and acceptance

Place `reproduce.sh` beside a fresh `repo`, set `OUTPUT_DIR`, and from their common directory run:

```bash
./reproduce.sh --target bert-squad
```

The script creates `./bert-squad`, stages a writable source copy plus read-only input links,
creates an environment solely from the shared uv cache, builds checked-in LoadGen, preprocesses
the full split, checks GPU memory, runs the requested command with Offline left at its default,
and evaluates the resulting LoadGen log. It preserves phase logs and writes all three declared
outputs. Accept only if outputs are nonempty, the detail log identifies AccuracyOnly, the run log
identifies a CUDA device with `pytorch device: `, and evaluator stdout contains exactly one finite
JSON object with `exact_match` and `f1`. `report.json` copies those values exactly as printed.

Extractive QA tests whether a model can locate answers in supplied evidence. This reproduction is
a semantic check of the BERT SUT, byte-encoded LoadGen output, and post-processing before any
systems-performance comparison (`repo/language/bert/README.md`). No benchmark-paper citation is
included in supplied artifacts, and this card makes no endorsement claim.
