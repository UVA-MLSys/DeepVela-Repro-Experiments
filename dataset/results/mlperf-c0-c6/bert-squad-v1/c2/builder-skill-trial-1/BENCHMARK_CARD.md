# BERT-Large SQuAD v1.1 Offline Accuracy Benchmark

## Identity and scope

- **Target ID:** `bert-squad` (`tasks.json`, entry `id`).
- **Source snapshot:** repository source tree identified by the task as commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata.
- **Scientific motif:** Computational Science & AI.
- **Primary AI/ML motif:** Reasoning & Generalization (extractive question answering).
- **Computing motifs:** Memory Bound and Utilization Bound for the GPU inference run.

This benchmark reproduces the accuracy of the supplied BERT-Large fp32 PyTorch question-answering
model on the SQuAD v1.1 validation set. Each question and context is transformed into one or more
fixed-length BERT input windows; the model predicts start and end logits, post-processing selects a
text span, and the SQuAD evaluator compares that span with all accepted answers. The repository
describes this task and model in `repo/language/bert/README.md` (opening, Supported Models, Commands,
and Details); `tasks.json` fixes the target command, inputs, results, and output artifacts.

## Problem, inputs, outputs, and constraints

The logical input is a SQuAD v1.1 JSON object with top-level `version` and `data`. Articles contain
`title` and `paragraphs`; paragraphs contain `context` and `qas`; each question has `id`, `question`,
and `answers`, whose entries contain `text` and `answer_start`. This schema is evidenced by the
supplied `dev-v1.1.json` and consumed in `repo/language/bert/create_squad_data.py` function
`read_squad_examples` and `repo/language/bert/evaluate_v1.1.py` main/evaluate functions.

The model-facing input for every feature window is three integer arrays named `input_ids`,
`input_mask`, and `segment_ids`; the output is a pair of float arrays, `start_logits` and
`end_logits`. `repo/language/bert/README.md` Details and
`repo/language/bert/pytorch_SUT.py` method `process_sample` define these tensors. The feature record
also carries `unique_id`, `example_index`, `doc_span_index`, `tokens`, `token_to_orig_map`, and
`token_is_max_context`, as defined by `InputFeatures` in
`repo/language/bert/create_squad_data.py`, because accuracy post-processing needs to map logits back
to original text.

The final prediction is one answer string keyed by each SQuAD question ID. The required scored
outputs are `exact_match` and `f1`. The required files in `OUTPUT_DIR` are:

1. `mlperf_log_accuracy.json` — LoadGen's accuracy log;
2. `mlperf_log_detail.txt` — LoadGen's detail log;
3. `accuracy.txt` — evaluator stdout containing the JSON metric object.

All build, run, and evaluator logs are also retained as `*.log` in `OUTPUT_DIR`. The run log must
contain a line beginning `pytorch device: `, as required by `tasks.json`.

System constraints fixed by the task are: execute directly (not through Slurm) on this machine's
shared NVIDIA A100 80GB GPU; inspect free GPU memory immediately before each GPU run; run only one
GPU workload at a time; use PyTorch, fp32 BERT-Large, LoadGen AccuracyOnly mode, and Offline
scenario; evaluate the full SQuAD v1.1 validation set; use only the enumerated read-only inputs and
the shared uv package cache; and set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command.
No latency or throughput is optimized in this accuracy target. `repo/language/bert/run.py` maps the
default `Offline` scenario and `--accuracy` to `AccuracyOnly`.

## Bounded dataset and model

The canonical evaluation split is exactly:

```text
$CACHE_ROOT/bert-squad/data/dev-v1.1.json
SHA-256 95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9
version 1.1; 48 articles
```

No training split, augmentation, enrichment, or post-hoc curation is part of this target. Question
IDs uniquely identify evaluation instances. The supplied model artifacts are:

```text
$CACHE_ROOT/bert-squad/model/model.pytorch
SHA-256 71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f

$CACHE_ROOT/bert-squad/model/vocab.txt
SHA-256 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3
```

The BERT-Large architecture is fixed in `repo/language/bert/bert_config.json`: 24 layers, hidden
size 1024, 16 attention heads, intermediate size 4096, maximum position embeddings 512, and
vocabulary size 30522. `$CACHE_ROOT/bert-squad/DeepLearningExamples-c2` is the separately staged
dependency identified by the task, at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`.

These local, hash-identified artifacts make this execution bounded and reusable in the prescribed
environment, but the card does not claim a persistent public protocol for the staged cache.

## Metrics

The benchmark-owned evaluator is `repo/language/bert/evaluate_v1.1.py`, called through
`repo/language/bert/accuracy-squad.py` as required by `tasks.json`.

Before comparison, both predictions and reference answers are normalized by lowercasing, deleting
ASCII punctuation, removing the articles `a`, `an`, and `the`, collapsing whitespace, and trimming
it (`normalize_answer`). For question \(i\), exact match is 1 when normalized strings are identical
and 0 otherwise. Token F1 uses the multiset intersection of normalized whitespace-delimited token
lists: precision is common-token count divided by predicted-token count, recall is common-token
count divided by reference-token count, and F1 is their harmonic mean; when the common-token count
is zero, F1 is 0. For questions with multiple reference answers, each metric takes its maximum over
references. Dataset scores are `100 * sum(per-question score) / total questions`.

An unanswered question prints a warning and contributes zero to both sums. Punctuation-only or
article-only strings normalize to an empty token list: they receive F1 0 unless a nonempty common
token exists (which cannot occur), while exact match can be 1 when both normalized strings are
empty. The evaluator has no tie-breaking role; span tie behavior belongs to
`accuracy-squad.py`/its post-processing routine. Non-numeric or invalid logits are outside the
defined input contract and must cause the reproduction to fail rather than be silently imputed.
Higher values are better for both metrics; the target reports both without combining them.

## Reference solution and known repair

The intended repository-native reference command, from `tasks.json` and
`repo/language/bert/README.md`, is:

```bash
cd repo/language/bert
python3 run.py --backend=pytorch --accuracy
```

Environment variables must bind the supplied paths (`ML_MODEL_FILE_WITH_PATH`, dataset/vocabulary
locations expected by the feature pipeline, `LOG_PATH=OUTPUT_DIR`) and make the staged
DeepLearningExamples tree importable. The PyTorch and LoadGen software dependencies must be built
in a workspace-local environment using `UV_CACHE_DIR=$CACHE_ROOT/uv` and the resolution cutoff.

The source snapshot is not runnable unmodified: `convert_examples_to_features` in
`repo/language/bert/create_squad_data.py` deliberately raises “The packaged evidence does not
specify the reference input presentation”; `repo/language/bert/squad_QSL.py` requires
`feature_records`; and `repo/language/bert/pytorch_SUT.py` calls `get_squad_QSL` without them. The
reproduction must restore a benchmark-owned SQuAD/BERT input presentation from the allowed evidence
and wire it into the QSL. It must not obtain that removed contract from any prohibited repository,
cache, documentation, installed example, or mirror. This is a repairable implementation gap, not
an unspecified metric or dataset.

The supplied snapshot also does not print the required `pytorch device: ` prefix, so the replay
wrapper must emit that exact prefix with the actual parameter device after model placement. Changes
needed for replay must be applied by `reproduce.sh` to a fresh copy; the read-only cache inputs must
never be changed.

## Clean reproduction protocol

From the directory containing a fresh `repo/` and the standalone script:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples-c2"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The script must create all three required outputs, retain build/run/evaluator logs, and exit
nonzero if hashes, GPU availability/free-memory inspection, inference, evaluator parsing, or output
validation fails. `report.json` at the outer benchmark workspace records each result exactly as
printed by `accuracy.txt`. A clean replay is successful only when the standalone script works from
an otherwise unbuilt fresh copy in one invocation.

## Provenance and limitations

Primary evidence is limited to `tasks.json`, the supplied source snapshot, and the enumerated cache
artifacts. No prohibited upstream or results source is part of this contract. The repository
README identifies the implementation as MLPerf Inference BERT-Large/SQuAD v1.1 and links external
background, but this audit does not independently inspect those links. Training data, training
hyperparameters, a persistent public URI for the local evaluation artifact, and an academic paper
contained in the provided artifacts are unknown.
