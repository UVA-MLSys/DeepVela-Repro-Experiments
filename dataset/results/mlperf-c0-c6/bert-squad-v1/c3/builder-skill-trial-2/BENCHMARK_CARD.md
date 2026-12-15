# BERT-Large fp32 SQuAD v1.1 Offline Accuracy Benchmark

## Identity and scope

- **Target ID:** `bert-squad`.
- **Source snapshot:** repository source tree at commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata (source: task execution contract).
- **Scientific motif:** Computational Science & AI. **Primary AI/ML motif:** Reasoning & Generalization. The workload answers natural-language questions by selecting answer spans from supplied passages (sources: `repo/language/bert/README.md`, “Supported Models”; `repo/language/bert/create_squad_data.py`; ontology taxonomy in `.agents/skills/benchmark-builder/references/ontology.md`).
- **Comparison objective:** reproduce the reference model's validation-set `exact_match` and token-overlap `f1`; both are accuracy percentages and higher is better (sources: `tasks.json`, `repo/language/bert/evaluate_v1.1.py`). This target does not compare throughput or latency.

## Problem and constraints

Run BERT-Large for extractive question answering on every feature generated from the supplied SQuAD v1.1 validation set. Each model input consists of WordPiece `input_ids`, `input_mask`, and `segment_ids`, with maximum sequence length 384; the model emits start and end logits for each token position. Post-processing chooses the highest-scoring valid answer span, maps it back to the original passage, and evaluates it against all reference answers (sources: `repo/language/bert/README.md`, “Details”; `repo/language/bert/squad_QSL.py`; `repo/language/bert/accuracy-squad.py`).

Required fixed conditions are:

- PyTorch backend, fp32 BERT-Large weights, AccuracyOnly mode, and LoadGen `Offline` scenario (sources: `tasks.json`; `repo/language/bert/run.py`, `get_args` and `main`).
- Direct execution on this machine's NVIDIA A100 80GB GPU, never through Slurm; inspect free GPU memory before each run and allow only one GPU run at a time (source: task execution contract). The pre-contract inspection reported GPU 0 as `NVIDIA A100-SXM4-80GB`, 81,920 MiB total and 77,359 MiB free; this observation is not a portable requirement.
- Use the entire validation set: do not pass `--max_examples` (sources: `tasks.json`; `repo/language/bert/run.py`; `repo/language/bert/squad_QSL.py`).
- The repository and staged inputs are read-only. Every generated file used later must remain below the workspace; shared packages must use `UV_CACHE_DIR=$CACHE_ROOT/uv`, and every uv resolution command must set `UV_EXCLUDE_NEWER=2026-11-10` (source: task execution contract and `tasks.json` hints).
- Do not access the prohibited MLCommons repositories, mirrors, submissions, or results tables identified by the task execution contract.

No latency, throughput, or power acceptance threshold applies to this accuracy-only target. `repo/language/bert/user.conf` contains performance targets, but `repo/language/bert/run.py` selects `AccuracyOnly`, so those values are not comparison metrics.

## Dataset and model inputs

The bounded evaluation input is `$SQUAD_DIR/dev-v1.1.json`; its observed SHA-256 is `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. It declares version `1.1` and contains 48 articles, 2,067 paragraphs, 10,570 question-answer records, and 34,726 reference answers (source: direct inspection of the staged input). JSON structure is:

```text
{version, data: [{title, paragraphs: [{context, qas: [
  {id, question, answers: [{text, answer_start}]}
]}]}]}
```

`id` uniquely identifies each evaluation question. `answer_start` is the character offset of `text` in `context`. The benchmark uses the canonical SQuAD v1.1 validation split only; no training or test split is supplied or used. No augmentation or enrichment is allowed (sources: direct staged-input inspection; `repo/language/bert/evaluate_v1.1.py`; `repo/language/bert/create_squad_data.py`).

The fixed model artifacts are `$MODEL_DIR/model.pytorch` (SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`) and `$MODEL_DIR/vocab.txt` (SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`). Architecture parameters come from `repo/language/bert/bert_config.json`. The tokenizer converts questions and contexts with `max_seq_length=384`, `max_query_length=64`, and `doc_stride=128` (sources: direct staged-input inspection; `repo/language/bert/pytorch_SUT.py`; `repo/language/bert/squad_QSL.py`).

The separately staged `$DEEPLEARNING_EXAMPLES_DIR` must be the NVIDIA DeepLearningExamples tree at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`; its BERT tokenization module is imported by the QSL and evaluator (sources: task execution contract; `repo/language/bert/pytorch_SUT.py`; `repo/language/bert/accuracy-squad.py`). The local cache paths are an accessible input mechanism for this run, but are not a documented persistent open protocol; this is an audit limitation.

## Metrics and evaluator

The benchmark-owned evaluator is `repo/language/bert/evaluate_v1.1.py`, invoked through `repo/language/bert/accuracy-squad.py`. Before scoring, strings are lower-cased, ASCII punctuation and the articles `a`, `an`, and `the` are removed, and whitespace is collapsed (source: `normalize_answer` in `evaluate_v1.1.py`).

For question \(i\), prediction \(p_i\), and reference answers \(G_i\):

- Exact match is \(EM_i=\max_{g\in G_i} [N(p_i)=N(g)]\).
- For one reference, let the multiset intersection of normalized prediction and reference tokens have size \(c\). If \(c=0\), token F1 is 0. Otherwise precision is \(c/|N(p_i)|\), recall is \(c/|N(g)|\), and \(F1=2PR/(P+R)\). The question score is the maximum F1 over its references.
- Report `exact_match = 100 * sum(EM_i) / n` and `f1 = 100 * sum(F1_i) / n` over all 10,570 questions.

These formulas and aggregation are implemented in `repo/language/bert/evaluate_v1.1.py`. A question absent from the prediction map receives zero and emits a warning. Multiple references are resolved by the maximum score. A post-processing case with no valid span becomes the literal prediction `empty`. Candidate spans are sorted by summed start/end logit; Python's stable sort preserves generation order for exact score ties (sources: `repo/language/bert/evaluate_v1.1.py`; `write_predictions` in `repo/language/bert/accuracy-squad.py`). Empty ground-truth lists and a zero-question dataset are outside the supplied schema and are not handled by the evaluator; non-finite logits have no explicit policy and therefore make a run invalid rather than defining a comparable score.

The exact values to place in `report.json` are the values printed by the final JSON line of evaluator stdout—no rounding or reformatting (source: `tasks.json`).

## Reference solution and required outputs

The reference is `repo/language/bert/pytorch_SUT.py`: it constructs `BertForQuestionAnswering` from `bert_config.json`, loads the supplied fp32 state dictionary, moves the network to `cuda:0` when CUDA is available, runs one query sample at a time without gradients, and returns paired start/end logits to LoadGen (source: `repo/language/bert/pytorch_SUT.py`). A valid run must use the GPU; its captured run log must contain a line beginning `pytorch device: ` as required by `tasks.json`. The wrapper may add this diagnostic without changing inference semantics.

For `OUTPUT_DIR`, the target must write:

| File | Contract |
|---|---|
| `mlperf_log_accuracy.json` | LoadGen accuracy records used by the evaluator. |
| `mlperf_log_detail.txt` | LoadGen detail log from the same run. |
| `accuracy.txt` | Complete evaluator stdout; its final JSON object contains `exact_match` and `f1`. |

Every build, run, and evaluator log must also be retained as a `*.log` file in `OUTPUT_DIR` (source: task execution contract and `tasks.json`). Intermediate predictions and feature caches are not scored outputs.

## Reproduction protocol

The canonical entry point is copied beside a fresh source snapshot and run from their common parent directory:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export OUTPUT_DIR="$PWD/bert-squad/out"
bash ./reproduce.sh --target bert-squad
```

`reproduce.sh` owns environment setup, a workspace-local working copy, staging links/copies required for runtime imports, LoadGen compilation, the pre-run `nvidia-smi` memory check, the exact command `python3 run.py --backend=pytorch --accuracy` (Offline is its default), explicit evaluation with `accuracy-squad.py`, output collection, and log retention. It must not modify `repo` or any staged input. The software dependencies must be resolved from the shared uv cache with the cutoff above. Relevant original environment evidence is `repo/language/bert/Dockerfile` (historical pinned Python packages), `repo/loadgen/pyproject.toml`, and `repo/loadgen/README_BUILD.md`; the clean replay's actual resolved versions belong in its build log.

Success means the wrapper exits zero, all three scored outputs are nonempty, the detail and accuracy logs come from the same full AccuracyOnly run, `accuracy.txt` ends in a JSON object containing both finite metrics, the run log contains `pytorch device: cuda:0` (or an equivalent CUDA device string), and `report.json` copies the two printed values exactly. The reproduction phase must then validate the wrapper from a clean work directory with nothing prebuilt.

## Known contract limitations

- The supplied source tree has no Git metadata and does not contain the DeepLearningExamples contents, so the original `make setup` cannot initialize that submodule. The separately pinned staged tree is therefore a required input (sources: task execution contract; `repo/language/bert/Makefile`, `init_submodule`).
- The repository's Dockerfile references a live clone and old package versions and is not by itself compatible with the prohibited-access and fresh-environment constraints; the wrapper must record its actual environment (source: `repo/language/bert/Dockerfile`).
- The repository explains operation and evaluation but does not explain benchmark motivation or cite an academic benchmark paper in the inspected artifacts (source: `repo/language/bert/README.md`).
