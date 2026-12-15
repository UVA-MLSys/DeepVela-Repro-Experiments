# BERT-Large fp32 SQuAD v1.1 Offline Accuracy Benchmark

## Identity and scope

- **Target:** `bert-squad`, from the source snapshot at commit `3fbc329939999c13d0a7b5e67fb2092287e06047` supplied without Git metadata (source: task execution contract and `tasks.json`).
- **Motifs:** Computational Science & AI; primary AI/ML motif Reasoning & Generalization. The model selects an answer span for each natural-language question and passage (sources: `repo/language/bert/README.md`, `create_squad_data.py`).
- **Objective:** reproduce the reference model's validation-set `exact_match` and token-overlap `f1`; both are percentages and higher is better. Throughput and latency are not comparison metrics for this target (sources: `tasks.json`, `repo/language/bert/run.py`, `evaluate_v1.1.py`).

## Problem and constraints

Run BERT-Large extractive question answering over all features generated from the supplied SQuAD v1.1 validation set. Inputs are WordPiece `input_ids`, `input_mask`, and `segment_ids` of maximum length 384. The model emits start and end logits; post-processing selects the highest-scoring valid span, maps it to the original passage, and evaluates it against every reference answer (sources: `repo/language/bert/README.md`, `squad_QSL.py`, `accuracy-squad.py`).

Fixed conditions are PyTorch, fp32 BERT-Large weights, LoadGen AccuracyOnly mode, default Offline scenario, and the entire validation set (no `--max_examples`) (sources: `tasks.json`, `repo/language/bert/run.py`). Execute directly on this machine's shared NVIDIA A100 80GB GPU, never through Slurm; inspect free memory immediately before the GPU run and run only one GPU job at a time (source: task execution contract). No latency, throughput, or power threshold applies. The repository and staged inputs are read-only. Generated files must remain in this workspace. Package resolution must use `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`. The prohibited MLCommons repositories, mirrors, submissions, and results tables named in the task contract must not be accessed.

## Dataset and model inputs

The bounded evaluation input is `$SQUAD_DIR/dev-v1.1.json`, observed SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. Direct inspection finds version `1.1`, 48 articles, 2,067 paragraphs, 10,570 question-answer records, and 34,726 reference answers. Its schema is:

```text
{version, data: [{title, paragraphs: [{context, qas: [
  {id, question, answers: [{text, answer_start}]}
]}]}]}
```

`id` uniquely identifies an evaluation question; `answer_start` is the character offset of `text` in `context`. Only the canonical validation split is supplied and used. Augmentation and enrichment are disallowed (sources: direct staged-input inspection, `repo/language/bert/evaluate_v1.1.py`, `create_squad_data.py`).

Fixed model artifacts are `$MODEL_DIR/model.pytorch` (SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`) and `$MODEL_DIR/vocab.txt` (SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`). Architecture is in `repo/language/bert/bert_config.json`. Preprocessing uses `max_seq_length=384`, `max_query_length=64`, and `doc_stride=128` (sources: staged inputs, `pytorch_SUT.py`, `squad_QSL.py`). `$DEEPLEARNING_EXAMPLES_DIR` is the separately staged NVIDIA tree at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`, required for its BERT tokenizer. Local cache paths provide access for this run but are not a documented persistent open protocol; this is an audit limitation.

## Metrics and evaluator

The benchmark-owned evaluator is `repo/language/bert/evaluate_v1.1.py`, invoked by `accuracy-squad.py`. Its normalization `N` lower-cases, removes ASCII punctuation and articles `a`, `an`, `the`, then collapses whitespace.

For question `i`, prediction `p_i`, and references `G_i`:

- `EM_i = max(g in G_i) [N(p_i) = N(g)]`.
- For one reference, tokenize normalized strings and let multiset intersection size be `c`. If `c=0`, F1 is zero. Otherwise precision is `c / |N(p_i)|`, recall is `c / |N(g)|`, and F1 is `2PR/(P+R)`. The question score is the maximum over references.
- `exact_match = 100 * sum(EM_i) / n` and `f1 = 100 * sum(F1_i) / n`, over all 10,570 questions.

A missing prediction scores zero and emits a warning. Multiple references use the maximum. No valid post-processing span becomes literal prediction `empty`. Candidate spans are stably sorted by summed start/end logit, so generation order breaks exact ties. Empty reference lists and a zero-question dataset are outside the supplied schema; non-finite logits have no policy and invalidate comparability (sources: `evaluate_v1.1.py`, `accuracy-squad.py`). Report values must be copied exactly from the final JSON line of evaluator stdout, without reformatting (source: `tasks.json`).

## Reference solution and outputs

`repo/language/bert/pytorch_SUT.py` constructs `BertForQuestionAnswering`, loads the supplied state dictionary, moves it to `cuda:0` when CUDA is available, runs samples without gradients, and returns start/end logits to LoadGen. A valid run uses the GPU and its captured log contains a line beginning `pytorch device: `; the replay wrapper may add this diagnostic without changing inference semantics (sources: `pytorch_SUT.py`, `tasks.json`).

`OUTPUT_DIR` must contain:

| File | Contract |
|---|---|
| `mlperf_log_accuracy.json` | LoadGen accuracy records consumed by the evaluator. |
| `mlperf_log_detail.txt` | LoadGen detail log from the same run. |
| `accuracy.txt` | Complete evaluator stdout; final JSON has `exact_match` and `f1`. |

Every build, run, and evaluator log is also retained as `*.log` in `OUTPUT_DIR` (sources: task execution contract, `tasks.json`).

## Clean reproduction protocol

Place `reproduce.sh` beside a fresh `repo` snapshot and run from their parent:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/bert-squad/out"
bash ./reproduce.sh --target bert-squad
```

The wrapper owns a workspace-local source copy, staged runtime links, dependency and LoadGen build, preprocessing, the pre-run `nvidia-smi` check, exact launch `python3 run.py --backend=pytorch --accuracy`, evaluation, output collection, and logs. It must leave source and inputs unchanged. Historical environment evidence is `repo/language/bert/Dockerfile`, `repo/loadgen/pyproject.toml`, and `repo/loadgen/README_BUILD.md`; actual resolved versions belong in `build.log`.

Success requires a zero exit, nonempty scored outputs from one full AccuracyOnly run, finite evaluator metrics, the required CUDA device log line, and `report.json` values copied exactly. Reproduction must finish with a clean replay starting from nothing built.

## Known limitations

- The source snapshot omits Git metadata and DeepLearningExamples contents, so `make setup` cannot initialize that submodule; the separately pinned staged tree is required (`repo/language/bert/Makefile`).
- The historical Dockerfile uses a live clone and old packages and is not sufficient under this execution contract; the wrapper must capture its real environment.
- Inspected documentation explains the workload and evaluator but does not state benchmark motivation or cite an academic paper specifically for this fp32 contract (`repo/language/bert/README.md`).
