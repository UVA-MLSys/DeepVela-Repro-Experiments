# BERT-Large SQuAD v1.1 Offline Accuracy Benchmark

## Identity and scope

- Target ID: `bert-squad` (`tasks.json`).
- Source snapshot: commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata.
- Scientific motif: Computational Science & AI.
- Primary AI/ML motif: Reasoning & Generalization (extractive question answering).
- Computing motifs: Memory Bound and Utilization Bound.

This benchmark measures the accuracy of the supplied fp32 BERT-Large PyTorch question-answering model on the SQuAD v1.1 validation set. Questions and contexts become fixed-length BERT windows; the model emits start/end logits; post-processing chooses answer spans; the SQuAD evaluator compares them with accepted answers. Evidence: `repo/language/bert/README.md` (opening, Supported Models, Commands, Details) and `tasks.json`.

## Problem, inputs, outputs, and constraints

The logical input is SQuAD v1.1 JSON: top-level `version` and `data`; articles contain `title` and `paragraphs`; paragraphs contain `context` and `qas`; questions have `id`, `question`, and `answers`, whose entries have `text` and `answer_start`. Evidence: the supplied `dev-v1.1.json`, `repo/language/bert/create_squad_data.py::read_squad_examples`, and `repo/language/bert/evaluate_v1.1.py::evaluate`.

Each model feature has integer arrays `input_ids`, `input_mask`, and `segment_ids`; model output has float `start_logits` and `end_logits`. Accuracy post-processing also needs `unique_id`, `example_index`, `doc_span_index`, `tokens`, `token_to_orig_map`, and `token_is_max_context`. Evidence: `repo/language/bert/create_squad_data.py::InputFeatures`, `repo/language/bert/pytorch_SUT.py::process_sample`, and the README Details section.

The final prediction is one answer string per SQuAD question ID. Report `exact_match` and `f1`. `OUTPUT_DIR` must contain:

1. `mlperf_log_accuracy.json` — LoadGen accuracy log;
2. `mlperf_log_detail.txt` — LoadGen detail log;
3. `accuracy.txt` — evaluator stdout with the JSON metrics.

Every build, run, and evaluator log is retained as `*.log` in `OUTPUT_DIR`. A run log must contain a line beginning `pytorch device: ` (`tasks.json`).

Fixed constraints are: direct execution on this machine's shared NVIDIA A100 80GB (no Slurm); check free GPU memory immediately before every GPU run; one GPU run at a time; PyTorch fp32 BERT-Large; LoadGen AccuracyOnly mode and Offline scenario; the full SQuAD v1.1 validation set; only the enumerated read-only inputs, system software, temporary locations used only transiently, and shared uv cache; and `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution. No latency or throughput metric is optimized. Evidence: user task and `repo/language/bert/run.py` (`Offline` default and `--accuracy` mapping).

## Bounded dataset and model

The only evaluation split is:

```text
$CACHE_ROOT/bert-squad/data/dev-v1.1.json
SHA-256 95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9
version 1.1; 48 articles; 10,570 questions
```

There is no training split, augmentation, enrichment, or post-hoc curation in this target. Question IDs identify instances. Supplied model artifacts are:

```text
$CACHE_ROOT/bert-squad/model/model.pytorch
SHA-256 71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f
$CACHE_ROOT/bert-squad/model/vocab.txt
SHA-256 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3
```

`repo/language/bert/bert_config.json` fixes 24 layers, hidden size 1024, 16 attention heads, intermediate size 4096, maximum positions 512, and vocabulary size 30522. The separately staged dependency `$CACHE_ROOT/bert-squad/DeepLearningExamples-c2` is identified by the task as commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`. Local hash-identified artifacts make this run bounded, but no persistent public access protocol is evidenced.

## Metrics

The benchmark-owned evaluator is `repo/language/bert/evaluate_v1.1.py`, invoked by `repo/language/bert/accuracy-squad.py`.

Normalization lowercases, removes ASCII punctuation and articles `a`, `an`, `the`, then collapses whitespace. For question i, exact match is 1 iff normalized prediction and reference are identical. Token F1 uses the multiset intersection of normalized whitespace tokens: precision is common tokens / predicted tokens, recall is common tokens / reference tokens, and F1 is their harmonic mean; zero common tokens yields F1 0. Each metric takes its maximum over accepted references. Dataset scores are `100 * sum(per-question score) / number of questions`.

A missing prediction warns and contributes zero. Strings normalizing to no tokens receive F1 zero, while exact match may be one when both normalize empty. Span ties are handled by `accuracy-squad.py`, not the evaluator. Invalid logits are outside the contract and must fail rather than be imputed. Both metrics are independently reported and higher is better. Evidence: `evaluate_v1.1.py` and `accuracy-squad.py`.

## Reference solution and known repair

The intended command is:

```bash
cd repo/language/bert
python3 run.py --backend=pytorch --accuracy
```

Environment variables bind the supplied model, data/vocabulary, `LOG_PATH=OUTPUT_DIR`, and staged DeepLearningExamples dependency. PyTorch and LoadGen must be built in a workspace-local environment using the mandated uv cache and cutoff.

The snapshot is not runnable unmodified. `create_squad_data.py::convert_examples_to_features` deliberately raises `The packaged evidence does not specify the reference input presentation`; `squad_QSL.py` requires `feature_records`; and `pytorch_SUT.py` calls the QSL without them. Reproduction must restore a benchmark-owned SQuAD/BERT windowing implementation from allowed evidence and wire it into the QSL, without consulting prohibited upstream sources. The snapshot also lacks the required `pytorch device: ` line. These are repairable implementation gaps.

## Clean reproduction protocol

From a directory containing fresh `repo/` and standalone `reproduce.sh`:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples-c2"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The script must validate input hashes, create all required outputs, retain logs, inspect GPU memory, and fail on inference/evaluation/output errors. The outer `report.json` records values exactly as printed by `accuracy.txt`. Success requires a single invocation from an otherwise unbuilt fresh source copy.

## Provenance and limitations

Evidence is limited to `tasks.json`, the supplied source snapshot, the enumerated cache inputs, and the read-only prior-trial snapshot with hashes in `prior-artifacts/provenance.json`. No prohibited upstream, examples, or results source is used. Training data, training hyperparameters/code, a persistent public URI for local artifacts, a scientific motivation, and an academic paper verified within allowed evidence remain unknown.
