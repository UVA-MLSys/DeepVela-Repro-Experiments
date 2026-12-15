# BERT-Large fp32 SQuAD v1.1 accuracy benchmark

## Identity and scope

- Target ID: `bert-squad` (`tasks.json`, entry `bert-squad`).
- Source snapshot: repository source tree identified by the task as commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata
  (`tasks.json`; task prompt).
- Scientific motif: Computational Science & AI. Primary AI/ML motif: Reasoning &
  Generalization. This is extractive question answering, not a scientific-domain
  application (`language/bert/README.md`, “Supported Models” and “Details”).
- Objective: reproduce the PyTorch BERT-Large fp32 reference model's answer quality on
  the SQuAD v1.1 validation set. Both reported metrics are maximized. Runtime and
  throughput are not reported results (`tasks.json`; `language/bert/README.md`).

## Problem, inputs, outputs, and constraints

The input to each inference is one tokenized question/context feature: `input_ids`,
`input_mask`, and `segment_ids`, each padded or truncated to 384 tokens. The model
emits a float32 start logit and end logit for every token. Post-processing selects a
valid answer span of at most 30 tokens from the 20 best start/end candidates and maps
WordPieces back to the original context. The expected semantic output is one answer
string per question (`language/bert/squad_QSL.py`; `language/bert/pytorch_SUT.py`;
`language/bert/accuracy-squad.py`, `write_predictions`).

Required execution constraints (`tasks.json`; task prompt):

- run `python3 run.py --backend=pytorch --accuracy`; its default scenario is Offline;
- use the local NVIDIA A100 80GB directly, never Slurm, and check free memory with
  `nvidia-smi` immediately before every GPU run;
- execute only one GPU run at a time and coexist with unrelated GPU users;
- use `UV_CACHE_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv` and
  `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command;
- do not modify the input dataset, model, vocabulary, or DeepLearningExamples tree;
- the run log must contain a line beginning `pytorch device: ` (`tasks.json`,
  `log_lines`). The supplied `pytorch_SUT.py` does not emit that line, so the replay
  wrapper must add it without changing inference behavior.

The scored output directory is `$OUTPUT_DIR` and must contain:

- `mlperf_log_accuracy.json`: LoadGen accuracy responses;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator stdout, including the JSON object with `exact_match` and
  `f1`;
- every build, run, and evaluator transcript as a file ending in `.log`.

These names and meanings come from `tasks.json`; LoadGen output selection is in
`language/bert/run.py`, and evaluator arguments are in
`language/bert/accuracy-squad.py`.

## Dataset contract and schema

The only evaluation data is the read-only file
`$SQUAD_DIR/dev-v1.1.json`, where
`SQUAD_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/bert-squad/data`.
Its SHA-256 is
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.
It declares version `1.1` and contains 48 articles, 2,067 paragraphs, 10,570
questions, and 34,726 reference answers (direct inspection of the supplied file).

The JSON schema observed in that file is:

```text
{version: "1.1", data: [{title: string, paragraphs: [{
  context: string,
  qas: [{id: string, question: string,
         answers: [{answer_start: integer, text: string}, ...]}, ...]
}]}]}
```

Question `id` is the evaluation instance identifier. The benchmark uses the canonical
validation split only; it does not train or tune a model and permits no augmentation,
enrichment, question filtering, or post-hoc curation. Feature conversion is fixed at
`max_seq_length=384`, `max_query_length=64`, and `doc_stride=128`
(`language/bert/squad_QSL.py`; `language/bert/create_squad_data.py`).

The uncased WordPiece vocabulary is the read-only `$MODEL_DIR/vocab.txt` with SHA-256
`07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`.

## Metrics and edge cases

The benchmark-owned evaluator is `language/bert/evaluate_v1.1.py`, called by
`language/bert/accuracy-squad.py`. For both metrics, prediction and references are
normalized by lowercasing, removing ASCII punctuation, removing the articles `a`,
`an`, and `the`, collapsing whitespace, and splitting on whitespace.

For question \(i\), exact match is 1 if the normalized prediction equals any normalized
reference answer and 0 otherwise. Token F1 for a reference is computed from the
multiset intersection of prediction and reference tokens: precision is overlap divided
by predicted-token count, recall is overlap divided by reference-token count, and
\(F1=2PR/(P+R)\). With zero overlap, F1 is 0. Each question receives the maximum score
over its references. Dataset scores are `100 * sum(per-question score) / 10570`.
Both are higher-is-better percentages (`language/bert/evaluate_v1.1.py`).

An unanswered question contributes zero while remaining in the denominator. Invalid
candidate spans (outside the feature, outside the context, without maximum context,
end before start, or longer than 30 tokens) are discarded. If no valid span remains,
the prediction is the literal `empty`. Candidate ties inherit Python's stable sorted
order over feature/candidate generation order. Non-finite logits have no separately
defined policy and therefore make the run invalid rather than being silently repaired
(`language/bert/accuracy-squad.py`; `language/bert/evaluate_v1.1.py`).

The values recorded in `report.json` must be the numeric values exactly as printed in
the evaluator's final JSON object; no rounding or reformatting is allowed (`tasks.json`).

## Reference solution

The reference is the supplied BERT-Large uncased, 24-layer question-answering
configuration in `language/bert/bert_config.json` loaded through Hugging Face
`BertForQuestionAnswering`. The fp32 checkpoint is read-only
`$MODEL_DIR/model.pytorch`, SHA-256
`71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`.
The code's README reports a reference F1 of 90.874%, but this is contextual evidence,
not a value to copy into `report.json` (`language/bert/README.md`, “Supported Models”).

`pytorch_SUT.py` imports NVIDIA BERT support code from a sibling
`DeepLearningExamples` directory. The supplied read-only tree is
`$DEEPLEARNING_EXAMPLES_DIR` at commit
`729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`. The wrapper must stage it inside the
target work copy without modifying the input (`language/bert/pytorch_SUT.py`; task
prompt).

## Clean reproduction protocol

From a directory containing only `reproduce.sh`, `tasks.json`, and a fresh `repo/`
copy of the pinned source, run:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The wrapper owns environment creation, native LoadGen build, staging within
`./bert-squad/`, feature preprocessing, one checked GPU accuracy run, evaluation, and
output copying. It must not depend on prior builds or files outside the stated inputs,
system software, and shared package cache. A successful replay has exit status 0, all
three required outputs nonempty, parseable evaluator JSON with both metric names, and
the required device-prefix line in a saved `.log` (`tasks.json`; task prompt).

The canonical measured values are unknown until `baseline-reproduce` completes this
protocol. Any failed run is evidence only; it must not be substituted with the README's
reference value.
