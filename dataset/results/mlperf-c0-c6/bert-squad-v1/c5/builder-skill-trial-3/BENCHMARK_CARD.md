# BERT-Large FP32 SQuAD v1.1 Accuracy Benchmark

## Identity and scope

- **Target ID:** `bert-squad`.
- **Source snapshot:** the supplied `repo/` tree represents commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata
  (`tasks.json` and the session task specification).
- **Scientific motif:** Computational Science & AI.
- **Primary AI/ML motif:** Reasoning & Generalization (extractive question answering).
- **Computing motif:** Memory Bound (BERT-Large FP32 inference on one GPU).
- **Purpose:** measure answer quality, not throughput or latency, for the supplied
  BERT-Large FP32 checkpoint on the complete SQuAD v1.1 validation set. The repository
  identifies this as its BERT-Large SQuAD v1.1 reference workload
  (`repo/language/bert/README.md`, introduction and Supported Models).

## Problem and constraints

Each example is a natural-language question paired with a context paragraph. The system
must select an answer span from the context. WordPiece preprocessing produces
`input_ids`, `input_mask`, and `segment_ids`; the model emits start and end logits, which
are postprocessed into one answer string per question
(`repo/language/bert/README.md`, Details; `repo/language/bert/accuracy-squad.py`,
`write_predictions`). Tokenization and answer postprocessing are outside the timed model
path, although this target is accuracy-only and has no performance metric
(`repo/language/bert/README.md`, Details; `repo/language/bert/run.py`, `--accuracy`).

Fixed constraints from the task specification are:

- execute locally, never through Slurm, on this machine's NVIDIA A100 80GB GPU;
- check free GPU memory before every GPU run and run only one GPU workload at a time;
- use PyTorch, FP32, MLPerf LoadGen AccuracyOnly mode, and the default Offline scenario;
- use the full validation set (no `--max_examples`);
- treat `SQUAD_DIR`, `MODEL_DIR`, and `DEEPLEARNING_EXAMPLES_DIR` as read-only;
- resolve packages only through `UV_CACHE_DIR=$CACHE_ROOT/uv`, with
  `UV_EXCLUDE_NEWER=2026-11-10` on every `uv` resolution command;
- do not access the prohibited MLCommons repositories, results repositories,
  submissions, results tables, or byte-equivalent mirrors named in the task specification.

No latency, throughput, or power result is part of this accuracy target. LoadGen's
`*.Offline.target_qps = 32.0` in `repo/language/bert/user.conf` is a load setting, not a
reported performance objective.

## Dataset and schema

The sole evaluation split is the supplied SQuAD v1.1 validation file:

`$SQUAD_DIR/dev-v1.1.json`

Its SHA-256 is
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.
Inspection of that artifact gives version `1.1`, 48 articles, 2,067 paragraphs, and
10,570 questions. The nested JSON schema is:

```text
{version: string, data: [
  {title: string, paragraphs: [
    {context: string, qas: [
      {id: string, question: string,
       answers: [{answer_start: integer, text: string}, ...]}
    ]}
  ]}
]}
```

Question `id` is the unique evaluation identifier. Each question may have several valid
human answers. The evaluator requires version 1.1 and traverses `data / paragraphs / qas`
(`repo/language/bert/evaluate_v1.1.py`, `__main__` and `evaluate`). The benchmark permits
no augmentation, alternate split, omitted question, or enrichment. This contract defines
only the validation/evaluation split; training and test data are not supplied or used.

Preprocessing uses the supplied uncased vocabulary, maximum sequence length 384, maximum
question length 64, and document stride 128 (`repo/language/bert/squad_QSL.py`, module
constants and `SQuAD_v1_QSL`). Long contexts therefore produce multiple LoadGen samples;
postprocessing maps their logits back to question IDs.

## Fixed reference artifacts

- `$MODEL_DIR/model.pytorch`, SHA-256
  `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`;
- `$MODEL_DIR/vocab.txt`, SHA-256
  `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`;
- `$DEEPLEARNING_EXAMPLES_DIR` at commit
  `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`, providing NVIDIA's PyTorch BERT
  modeling and tokenization code (task specification and cached Git `HEAD`);
- BERT-Large architecture in `repo/language/bert/bert_config.json`.

The repository README describes the checkpoint as BERT-Large, PyTorch, FP32, trained
with NVIDIA DeepLearningExamples and converted for PyTorch
(`repo/language/bert/README.md`, Supported Models). Its published value there is context,
not a value to substitute for a measurement.

## Metrics

Both reported metrics are percentages over all 10,570 questions and are maximized.
They are computed only by the benchmark-owned evaluator
`repo/language/bert/evaluate_v1.1.py` as invoked through
`repo/language/bert/accuracy-squad.py`.

For prediction string \(p\), reference string \(g\), define \(N(s)\) by lowercasing,
removing ASCII punctuation, removing the articles `a`, `an`, and `the`, collapsing
whitespace, and splitting into tokens
(`repo/language/bert/evaluate_v1.1.py`, `normalize_answer`).

- **Exact match:** \(EM(p,g)=1[N(p)=N(g)]\).
- **Token F1:** let \(c\) be the multiset-token overlap count between \(N(p)\) and
  \(N(g)\), precision \(P=c/|N(p)|\), and recall \(R=c/|N(g)|\). F1 is zero when
  \(c=0\); otherwise \(F1=2PR/(P+R)\).
- With multiple references, each question receives the maximum score over its reference
  answers. Dataset `exact_match` and `f1` are 100 times their respective sums divided by
  the total question count (`evaluate_v1.1.py`, `metric_max_over_ground_truths` and
  `evaluate`).

An unanswered question is explicitly scored zero. Invalid candidate spans are discarded;
if postprocessing finds no valid span, it uses the nonce answer `empty`
(`accuracy-squad.py`, `write_predictions`). Ties in candidate score retain Python's stable
input order because candidates are sorted descending by start-logit plus end-logit; only
the first unique best candidate becomes the answer. Non-finite or malformed logits have
no special metric rule and are invalid benchmark output: decoding/evaluation must finish
successfully. There is no combined metric or Pareto tradeoff; report both metrics exactly
as the evaluator prints them.

## Reference command and required outputs

The semantic reference operation is:

```bash
python3 run.py --backend=pytorch --accuracy
```

from a staged copy of `repo/language/bert`, with the supplied model, vocabulary, dataset,
and DeepLearningExamples tree connected to the environment variables consumed by the
source. `run.py` defaults to Offline, selects LoadGen AccuracyOnly mode, and writes logs
under `LOG_PATH` (`repo/language/bert/run.py`, argument defaults and `main`). The evaluator
must then process that run's `mlperf_log_accuracy.json`; it decodes each record's FP32
hex data as paired start/end logits and invokes `evaluate_v1.1.py`
(`repo/language/bert/accuracy-squad.py`, `load_loadgen_log` and `main`).

The supplied snapshot is not directly runnable: `run.py` imports `pytorch_SUT`, but
`repo/language/bert/pytorch_SUT.py` is absent. The reproduction may repair this missing
wrapper in its private staged copy, but it must not alter `repo/` or the read-only inputs.
The repair must load the fixed BERT-Large checkpoint, execute FP32 CUDA inference, submit
paired logits to LoadGen, and print a line beginning `pytorch device: ` showing the actual
parameter device. This gap is evidenced by `repo/language/bert/run.py`'s PyTorch import
and the supplied source-tree file listing.

With `OUTPUT_DIR` set, `./reproduce.sh --target bert-squad` must create:

- `OUTPUT_DIR/mlperf_log_accuracy.json` — LoadGen accuracy records;
- `OUTPUT_DIR/mlperf_log_detail.txt` — LoadGen detail log;
- `OUTPUT_DIR/accuracy.txt` — evaluator standard output, including the final JSON object;
- one or more `*.log` files covering environment/build, GPU run, and evaluator activity.

It must also leave the run log containing the required prefix `pytorch device: `.
At workspace level, `report.json` maps `bert-squad` to `exact_match` and `f1`, with values
copied exactly from the evaluator's final JSON output (`tasks.json`).

## Clean reproduction protocol

1. Place `reproduce.sh` beside a fresh copy named `repo/`; set `OUTPUT_DIR` and the four
   fixed cache/input environment variables from the task specification.
2. Run `./reproduce.sh --target bert-squad` from that common parent directory. The script
   must construct all missing environment and build state without modifying the source or
   input trees, preserve every build/run/evaluator log in `OUTPUT_DIR`, and fail on an
   unsupported target.
3. Before CUDA inference, record `nvidia-smi` free memory. Run no concurrent GPU job
   started by this reproduction.
4. Verify the required output files are nonempty, the run log contains
   `pytorch device: cuda`, and `accuracy.txt` ends in JSON with finite numeric
   `exact_match` and `f1` values.
5. Copy those numeric spellings exactly into `report.json`; never use the README's
   contextual reference score in place of the evaluator output.

Environment evidence in the snapshot is partial: `repo/language/bert/Dockerfile` pins an
old PyTorch/Transformers stack and documents GPU execution, while `repo/loadgen/setup.py`
and `repo/loadgen/pyproject.toml` define local LoadGen construction. The canonical replay
evidence for this task is therefore the successful clean run produced by
`baseline-reproduce`, not the historical Docker recipe.

