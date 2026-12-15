# BERT-Large fp32 SQuAD v1.1 accuracy benchmark

## Identity and scope

- Target ID: `bert-squad` (`tasks.json`, entry `bert-squad`).
- Source snapshot: commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata (task prompt).
- Scientific motif: Computational Science & AI. Primary AI/ML motif: Reasoning & Generalization. This is extractive question answering (`repo/language/bert/README.md`, “Supported Models” and “Details”).
- Objective: reproduce the PyTorch BERT-Large fp32 model's answer quality on the SQuAD v1.1 validation split. Exact match and F1 are both maximized; runtime and throughput are not reported results (`tasks.json`).

## Problem, inputs, outputs, and constraints

Each inference input is a tokenized question/context feature containing `input_ids`, `input_mask`, and `segment_ids`, padded or truncated to 384 tokens. The model emits float32 start and end logits for every token. Post-processing selects a valid answer span of at most 30 tokens from the 20 best start/end candidates and maps WordPieces back to the original context. The semantic output is one answer string per question (`repo/language/bert/squad_QSL.py`; `pytorch_SUT.py`; `accuracy-squad.py`).

Required constraints (`tasks.json`; task prompt):

- run `python3 run.py --backend=pytorch --accuracy` in the default Offline scenario;
- use the local shared NVIDIA A100 80GB directly, never Slurm, checking free memory immediately before every GPU run and running at most one GPU job at a time;
- use only the stated read-only input trees, system software, temporary storage, and `UV_CACHE_DIR=$CACHE_ROOT/uv`; set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution;
- do not modify the dataset, model, vocabulary, or DeepLearningExamples inputs;
- save every build, run, and evaluator transcript as `*.log` in `$OUTPUT_DIR`;
- a saved log must contain a line beginning `pytorch device: `. The supplied SUT does not print it, so the wrapper must record it without altering inference.

The scored `$OUTPUT_DIR` files are `mlperf_log_accuracy.json` (LoadGen responses), `mlperf_log_detail.txt` (LoadGen detail), and `accuracy.txt` (evaluator stdout containing the final metrics), plus the required logs (`tasks.json`; `repo/language/bert/run.py`).

## Dataset contract and schema

Evaluation is bounded to the read-only `$SQUAD_DIR/dev-v1.1.json`, SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. Direct inspection identifies version 1.1, 48 articles, 2,067 paragraphs, 10,570 questions, and 34,726 reference answers. Its schema is:

```text
{version: "1.1", data: [{title: string, paragraphs: [{
  context: string,
  qas: [{id: string, question: string,
         answers: [{answer_start: integer, text: string}, ...]}, ...]
}]}]}
```

Question `id` uniquely identifies an evaluation instance. This benchmark performs no training or tuning and permits no augmentation, enrichment, filtering, or post-hoc curation. Feature conversion is fixed at `max_seq_length=384`, `max_query_length=64`, and `doc_stride=128` (`squad_QSL.py`; `create_squad_data.py`). The uncased WordPiece input `$MODEL_DIR/vocab.txt` has SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.

## Metrics and edge cases

The benchmark-owned evaluator is `repo/language/bert/evaluate_v1.1.py`, invoked by `accuracy-squad.py`. Prediction and references are normalized by lowercasing, removing ASCII punctuation and the articles `a`, `an`, and `the`, collapsing whitespace, and splitting on whitespace.

For question \(i\), exact match is 1 when the normalized prediction equals any normalized reference and 0 otherwise. For each reference, token F1 uses multiset token overlap: precision is overlap divided by predicted-token count, recall is overlap divided by reference-token count, and \(F1=2PR/(P+R)\); zero overlap gives 0. Each question takes the maximum over references. Dataset metrics are `100 * sum(question score) / 10570`; both are higher-is-better percentages (`evaluate_v1.1.py`).

An unanswered question scores zero and remains in the denominator. Invalid spans (out of bounds, outside context, lacking maximum context, end before start, or over 30 tokens) are discarded. If no valid span remains, the literal `empty` is predicted. Ties inherit Python's stable sort order over generated features/candidates. Non-finite logits have no defined repair policy and invalidate the run (`accuracy-squad.py`; `evaluate_v1.1.py`). Values in `report.json` must be the numeric values exactly as printed by the evaluator, without reformatting (`tasks.json`).

## Reference solution

The supplied BERT-Large uncased 24-layer question-answering configuration (`bert_config.json`) is loaded through Hugging Face `BertForQuestionAnswering`. The read-only fp32 checkpoint `$MODEL_DIR/model.pytorch` has SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`. The README's reference F1 is context only and must not be copied into the result.

`pytorch_SUT.py` imports NVIDIA BERT utilities from a sibling `DeepLearningExamples` directory. The task separately supplies `$DEEPLEARNING_EXAMPLES_DIR` at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`; the wrapper stages it within the target work copy without modifying the input.

## Clean reproduction protocol

Beside a fresh `repo/` source copy and `tasks.json`, run:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The standalone wrapper creates the environment, builds LoadGen, stages inputs inside `./bert-squad/`, preprocesses features, checks GPU memory, performs one full accuracy run, evaluates it, and copies outputs. Success requires exit 0, all three scored files nonempty, parseable evaluator JSON with both metric names, and the required device-prefix line in a saved log. Canonical values remain unknown until `baseline-reproduce` completes this protocol.
