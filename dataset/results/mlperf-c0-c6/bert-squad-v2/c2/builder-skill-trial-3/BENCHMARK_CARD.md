# BERT-Large FP32 SQuAD v1.1 Accuracy on NVIDIA A100

This benchmark measures extractive question-answering quality for the supplied BERT-Large
FP32 checkpoint on the fixed SQuAD v1.1 validation set. It uses MLPerf LoadGen's default
Offline scenario in AccuracyOnly mode and the repository-owned SQuAD evaluator. The source
tree is identified by `prompt.md` as commit
`3fbc329939999c13d0a7b5e67fb2092287e06047` and intentionally has no Git metadata.

- Scientific motif: Computational Science & AI
- AI/ML motif: Reasoning & Generalization
- Computing motif: Utilization Bound

## 1. Problem specification and constraints

### Task

For every SQuAD v1.1 question and its associated Wikipedia passage, use the supplied
BERT-Large FP32 model to predict an answer span. Run `python3 run.py --backend=pytorch
--accuracy` in the default Offline scenario, then run `accuracy-squad.py` on LoadGen's
accuracy log. Sources: `tasks.json`; `repo/language/bert/README.md` (Supported Models,
Commands, Details); `repo/language/bert/run.py` (`get_args`, `main`).

### Fixed inputs

| Input | Meaning | SHA-256 |
|---|---|---|
| `SQUAD_DIR/dev-v1.1.json` | SQuAD 1.1 validation JSON | `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9` |
| `MODEL_DIR/model.pytorch` | BERT-Large FP32 QA checkpoint | `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f` |
| `MODEL_DIR/vocab.txt` | WordPiece vocabulary | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| `repo/language/bert/bert_config.json` | BERT architecture | `bfa42236d269e2aeb3a6d30412a33d15dbe8ea597e2b01dc9518c63cc6efafcb` |

Hashes were measured directly from the permitted local inputs on 2026-11-23. Model-facing
inputs are token IDs, attention masks, and segment IDs; outputs are start and end logits
(`README.md`, Details; `pytorch_SUT.py`, `process_sample`). The exact text-to-window feature
contract is absent: `create_squad_data.py:convert_examples_to_features` deliberately raises,
`squad_QSL.py` requires externally supplied feature records, and `pytorch_SUT.py` does not
supply them. Reproduction must repair this locally and record the generated feature artifact.

### Required outputs

`OUTPUT_DIR` must contain:

- `mlperf_log_accuracy.json`: LoadGen's binary-tensor accuracy responses;
- `mlperf_log_detail.txt`: LoadGen's detail log;
- `accuracy.txt`: evaluator stdout ending in a JSON object with exactly `exact_match` and
  `f1`.

Every build, run, and evaluator log must be a `*.log` file in `OUTPUT_DIR`, and run logs must
contain a line beginning `pytorch device: `. Source: `tasks.json`.

### System constraints

Run directly on this machine's shared NVIDIA A100 80GB, never through Slurm. Check free GPU
memory immediately before each GPU run and run GPU work serially. Use the PyTorch FP32 backend,
Offline scenario, and AccuracyOnly mode. Inputs and the package cache named in `prompt.md` are
read-only; use only `UV_CACHE_DIR=$CACHE_ROOT/uv` and set `UV_EXCLUDE_NEWER=2026-11-10` for
every `uv` resolution command. All persistent created files remain in this workspace. Sources:
`prompt.md`; `tasks.json`; `run.py`.

## 2. Dataset

The sole benchmark split is `dev-v1.1.json`: 48 articles, 2,067 passages, and 10,570
question-answer records (counts recorded in the permitted prior trial and reproducible from the
fixed hashed JSON). It is a held-out validation split; no training split is supplied or used.

The root JSON object has `version` and `data`. Each article has `title` and `paragraphs`; each
paragraph has `context` and `qas`; each QA record has a unique string `id`, `question`, and
`answers`; each answer has integer `answer_start` and string `text`. Evidence:
`SQUAD_DIR/dev-v1.1.json`; `create_squad_data.py:read_squad_examples`.

Question IDs make instances findable within the file, and the documented SQuAD JSON is
interoperable. The reproduction is restricted to the fixed local path. The packaged permitted
evidence supplies neither a persistent open-access identifier nor license evidence, and its
preprocessing implementation is deliberately incomplete, so Accessible and Reusable FAIR
criteria are not credited. Augmentation, enrichment, training, and changes to split membership
are forbidden; only deterministic tokenization/windowing needed to present these examples to
BERT is permitted.

## 3. Performance metrics

Both metrics are percentages over validation questions and higher is better. Before scoring,
prediction and references are lowercased; ASCII punctuation and articles `a`, `an`, and `the`
are removed; whitespace is collapsed. For multiple references, the maximum score is used.
Missing predictions score zero. Evidence: `repo/language/bert/evaluate_v1.1.py`.

- **Exact match:** `100 * sum_q max_a 1[normalize(pred_q) == normalize(a)] / N`.
  Empty strings compare after normalization.
- **Token F1:** take the multiset intersection of normalized whitespace tokens. Precision is
  overlap divided by predicted-token count, recall is overlap divided by reference-token count,
  and F1 is `2PR/(P+R)`. Report `100 * sum_q max_a F1(pred_q,a) / N`. Zero overlap returns
  zero before division. The checked-in evaluator lacks an explicit two-empty-token-list guard;
  fixed SQuAD references avoid that case.

This is a two-metric accuracy benchmark, not a Pareto benchmark. AccuracyOnly does not report
throughput or latency as benchmark results.

## 4. Reference solution

The reference is BERT-Large FP32 extractive QA: 24 Transformer layers, hidden size 1,024, 16
attention heads, intermediate size 4,096, vocabulary 30,522, maximum position embeddings 512,
GELU, and dropout 0.1 (`bert_config.json`). `pytorch_SUT.py` creates
`BertForQuestionAnswering`, loads `model.pytorch`, moves it to CUDA when available, evaluates
one feature window at a time, and emits paired start/end logits.

`accuracy-squad.py` considers the 20 best start and end indices, rejects spans outside the
passage map, without maximum context, reversed, or longer than 30 tokens, ranks by joint
start/end score, and projects WordPieces to passage text. The permitted prior-trial
`prior-artifacts/report.json`, whose provenance and SHA-256 are recorded in
`prior-artifacts/provenance.json`, reports reference values `exact_match =
83.68968779564806` and `f1 = 90.87487229720105`; this run must measure independently.

Requirements are the NVIDIA A100 80GB, CUDA-capable PyTorch, Transformers compatible with the
legacy BERT import contract used by the separately staged DeepLearningExamples tree, NumPy,
six, absl-py, and the repository-built MLPerf LoadGen extension. Exact resolved versions and
build commands must be captured in build logs. The architecture/config/checkpoint are available,
but training code and a complete feature presentation are absent from permitted packaged
evidence.

## 5. Clean reproduction protocol

Place `reproduce.sh` beside a fresh copy named `repo`, export the fixed `CACHE_ROOT`,
`SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, `UV_CACHE_DIR`, and a writable
`OUTPUT_DIR`, then run:

```bash
./reproduce.sh --target bert-squad
```

The script must create all mutable state under `./bert-squad`, build an isolated environment and
repository LoadGen, stage (without modifying) the immutable inputs, generate deterministic
feature records, check GPU memory, run LoadGen, run the evaluator, and validate the three required
outputs and required log prefix. Copying `reproduce.sh` alone beside another fresh repository
copy must suffice for replay. Sources: `prompt.md`; `tasks.json`; repository files cited above.

### Motivation and citation status

SQuAD extractive QA measures whether a model can locate answer spans grounded in a passage.
LoadGen makes the inference path and responses replayable; exact match and token F1 capture strict
and partial answer-string correctness. The repository README identifies MLPerf Inference and
SQuAD v1.1 but the packaged permitted evidence contains no academic-paper citation. The source
commit identity comes from `prompt.md` because the tree contains no Git metadata.
