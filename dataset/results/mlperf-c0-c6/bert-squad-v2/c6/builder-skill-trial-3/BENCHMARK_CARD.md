# BERT-Large FP32 SQuAD v1.1 Accuracy on MLPerf LoadGen

This benchmark measures extractive question-answering accuracy for a fixed BERT-Large FP32
checkpoint on the SQuAD v1.1 validation set, with responses recorded by MLPerf LoadGen and decoded
by the repository evaluator. The governing target is `tasks.json`; source evidence is the supplied
tree at commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (Git metadata absent).

- Scientific motif: Computational Science & AI
- AI/ML motif: Reasoning & Generalization
- Computing motif: Utilization Bound

## 1. Problem specification and constraints

Given a SQuAD question and passage, tokenize them into BERT features, run the fixed BERT-Large QA
model, choose an answer span, and report validation-set exact match and F1. The canonical command is
`python3 run.py --backend=pytorch --accuracy`; `Offline` is its default scenario
(`repo/language/bert/run.py`, `get_args`).

The QSL uses WordPiece features with maximum sequence length 384, maximum query length 64, and
document stride 128. Model inputs are length-384 `input_ids`, `input_mask`, and `segment_ids`.
The SUT returns 384 start and 384 end FP32 logits per feature, serialized in LoadGen's accuracy log
(`repo/language/bert/squad_QSL.py`; `pytorch_SUT.py`; `README.md`, Details). The decoder uses the
top 20 start/end candidates, maximum answer length 30, and lower-cased alignment
(`accuracy-squad.py`). Required outputs in `OUTPUT_DIR` are:

- `mlperf_log_accuracy.json`: LoadGen accuracy responses;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout, including final JSON metrics.

Run directly, not through Slurm, one GPU run at a time on this machine's NVIDIA A100 80GB, checking
free memory immediately before inference. Use the supplied read-only inputs and only
`UV_CACHE_DIR=$CACHE_ROOT/uv`; set `UV_EXCLUDE_NEWER=2026-11-10` on every uv resolution command.
Run all validation examples (no `--max_examples`), do not access any prohibited upstream/result
source, and do not alter processes not started by this session. A run log must contain
`pytorch device: ` (`tasks.json`). These are validity constraints; only accuracy is reported.

## 2. Dataset

The bounded input is read-only `$SQUAD_DIR/dev-v1.1.json`, whose root declares SQuAD version 1.1.
It contains 48 articles, 2,067 paragraphs, 10,570 questions, and 34,726 answer annotations. Its
size is 4,854,279 bytes and SHA-256 is
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. The repository calls it the
SQuAD v1.1 validation set (`repo/language/bert/README.md`, Supported Models).

The JSON root has `version` and `data`. Each article has `title` and `paragraphs`; each paragraph
has `context` and `qas`; each QA has unique string `id`, `question`, and `answers`; each answer has
`text` and zero-based `answer_start`. The schema is consumed by
`repo/language/bert/create_squad_data.py` and `evaluate_v1.1.py`.

Only the canonical validation split is supplied and used. Training and test split construction,
size, and non-overlap are not established by local evidence. Question IDs make instances findable,
plain JSON supports interoperability, and the root version plus preprocessing source make this
artifact reusable. Persistent public access and dataset license are unknown under the permitted
evidence. No augmentation, enrichment, subsampling, or label edits are allowed.

## 3. Performance metrics

The benchmark-owned evaluator is `repo/language/bert/evaluate_v1.1.py`, called by
`accuracy-squad.py`. Both metrics are percentages over all 10,570 questions; higher is better.

Let `N(s)` lowercase text, remove ASCII punctuation, remove articles `a`, `an`, and `the`, and
collapse whitespace. For prediction `p` and annotation `g`, exact match is `1[N(p)=N(g)]`.
For F1, whitespace-tokenize normalized strings, let `c` be multiset intersection size, set F1 to
zero when `c=0`, otherwise use precision `c/|N(p)|`, recall `c/|N(g)|`, and their harmonic mean.
For multiple annotations, take the maximum score. Report `100 * sum(question scores) / 10570`.
Missing predictions log an error and score zero. Empty prediction and truth match for EM but have
F1 zero. Invalid spans are discarded; if none remains the decoder returns literal `empty`. Stable
descending Python sorts resolve ties in generation order (`evaluate_v1.1.py`; `accuracy-squad.py`).
There is no aggregate or tradeoff: report `exact_match` and `f1` exactly as printed.

## 4. Reference solution

The reference is supplied BERT-Large FP32 PyTorch `BertForQuestionAnswering`. Its config specifies
24 layers, hidden size 1024, 16 heads, intermediate size 4096, vocabulary size 30,522, position
limit 512, GELU, and dropout 0.1 (`bert_config.json`). It runs in eval mode without gradients,
one feature per inference call (`pytorch_SUT.py`). The README says it was trained with NVIDIA
DeepLearningExamples and converted from TensorFlow, but exact training hyperparameters and compute
are not specified in the pinned tree.

- `$MODEL_DIR/model.pytorch`: 1,340,665,723 bytes; SHA-256
  `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`.
- `$MODEL_DIR/vocab.txt`: 231,508 bytes; SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.
- `$DEEPLEARNING_EXAMPLES_DIR`: separately staged commit
  `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`.

The pinned README reports PyTorch FP32 F1 `90.874%`; exact match is not reported. This is an
expectation, not the reproduced result. Requirements are Linux, NVIDIA A100 80GB and driver,
C++14 compiler, Python, CUDA PyTorch, compatible Transformers, NumPy, Six, Abseil, and locally
built `mlperf_loadgen`. The historical Dockerfile pins torch 1.4.0, transformers 2.4.0, and numpy
1.18.0; a compatibility wrapper may use modern versions for the available A100/Python.

## 5. Reproducible protocol

From a fresh `repo` beside standalone `reproduce.sh`, set the five input/cache variables and an
absolute or caller-resolvable `OUTPUT_DIR`, then run `./reproduce.sh --target bert-squad`. The
wrapper must validate inputs, create an isolated environment/private work copy, build LoadGen,
retain build/run/evaluator `*.log` files, record `nvidia-smi` immediately before inference, run the
canonical full accuracy pass, and invoke the evaluator. Verify all three required outputs and the
device-prefix log line. Parse the final evaluator JSON and write its two values exactly into
workspace `report.json` under `bert-squad`.

The benchmark exists to verify that a fixed inference stack preserves question-answering quality
before performance comparisons. No benchmark-specific academic paper is established by permitted
local evidence. The repository README states Apache-2.0 for its code; dataset/model licenses are
not independently established here.
