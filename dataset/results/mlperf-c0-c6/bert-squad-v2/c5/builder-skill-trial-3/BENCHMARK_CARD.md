# BERT-Large FP32 SQuAD v1.1 Accuracy Benchmark

## Identity and scope

- **Target ID:** `bert-squad`.
- **Source snapshot:** supplied `repo/` at commit `3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata (`tasks.json`, task specification).
- **Motifs:** Computational Science & AI; primary AI/ML motif Reasoning & Generalization (extractive question answering); computing motif Memory Bound.
- **Purpose:** measure answer quality, not throughput or latency, for the fixed BERT-Large FP32 checkpoint on the complete SQuAD v1.1 validation set (`repo/language/bert/README.md`, introduction and Supported Models).

## Problem and constraints

Each example is a question and context paragraph. The model selects an answer span from the context. WordPiece preprocessing creates `input_ids`, `input_mask`, and `segment_ids`; the model produces start and end logits, which are postprocessed to one answer string per question (`repo/language/bert/README.md`, Details; `repo/language/bert/accuracy-squad.py`, `write_predictions`). Tokenization and answer postprocessing are outside the model path.

Fixed task constraints are:

- run directly, never through Slurm, on this machine's shared NVIDIA A100 80GB GPU;
- inspect free GPU memory before each GPU run and run only one GPU workload from this reproduction at a time;
- use PyTorch, FP32, LoadGen AccuracyOnly mode, and default Offline scenario;
- use the full validation set (no `--max_examples`);
- do not modify `SQUAD_DIR`, `MODEL_DIR`, or `DEEPLEARNING_EXAMPLES_DIR`;
- use only `UV_CACHE_DIR=$CACHE_ROOT/uv`, with `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution;
- respect the task's repository and results-source access prohibitions.

No latency, throughput, or power value is reported. The `*.Offline.target_qps = 32.0` entry in `repo/language/bert/user.conf` is a load setting, not a result.

## Dataset and schema

The sole evaluation split is `$SQUAD_DIR/dev-v1.1.json`, SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`. Direct inspection gives version 1.1, 48 articles, 2,067 paragraphs, and 10,570 questions. Its schema is:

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

Question `id` uniquely identifies an evaluation instance; a question can have several human answers. The evaluator requires version 1.1 and traverses `data / paragraphs / qas` (`repo/language/bert/evaluate_v1.1.py`, `__main__`, `evaluate`). No augmentation, alternate split, omitted question, or enrichment is allowed. Only validation/evaluation data is supplied; training and test splits are not part of this target.

Preprocessing uses the supplied uncased vocabulary, maximum sequence length 384, maximum question length 64, and document stride 128 (`repo/language/bert/squad_QSL.py`). Long contexts become multiple LoadGen samples; postprocessing maps their logits back to question IDs.

## Fixed reference artifacts

- `$MODEL_DIR/model.pytorch`, SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`;
- `$MODEL_DIR/vocab.txt`, SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`;
- `$DEEPLEARNING_EXAMPLES_DIR` at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`, supplying NVIDIA PyTorch BERT modeling/tokenization code (task specification; cached Git `HEAD`);
- BERT-Large architecture from `repo/language/bert/bert_config.json` (24 layers, hidden size 1024, 16 heads).

The README identifies this checkpoint as BERT-Large PyTorch FP32 trained using NVIDIA DeepLearningExamples and converted to PyTorch. Its contextual published score must not replace a measurement.

## Metrics

Both metrics are percentages over all 10,570 questions and are maximized. Only `repo/language/bert/evaluate_v1.1.py`, invoked via `accuracy-squad.py`, determines them.

For prediction (p), reference (g), normalize (N(s)) by lowercasing, removing ASCII punctuation, removing articles `a`, `an`, `the`, collapsing whitespace, then tokenizing (`evaluate_v1.1.py`, `normalize_answer`).

- **Exact match:** (EM(p,g)=1[N(p)=N(g)]).
- **Token F1:** let (c) be multiset token overlap, precision (P=c/|N(p)|), and recall (R=c/|N(g)|). F1 is zero if (c=0), otherwise (2PR/(P+R)).
- For multiple references, use the maximum score over answers. Dataset metrics are 100 times the per-question sums divided by total questions (`metric_max_over_ground_truths`, `evaluate`).

An unanswered question scores zero. Invalid spans are discarded; when no valid candidate exists, postprocessing emits `empty` (`accuracy-squad.py`, `write_predictions`). Stable descending sorting of start-plus-end logit candidates resolves ties by input order; the first unique best candidate is selected. Non-finite or malformed logits have no evaluator rule and are invalid output: decoding/evaluation must finish. There is no combined metric or tradeoff; report both numbers exactly as printed.

## Reference command and outputs

The semantic operation is:

```bash
python3 run.py --backend=pytorch --accuracy
```

Run it from a private staged copy of `repo/language/bert`, wiring the fixed inputs through the environment variables used by the source. `run.py` defaults to Offline, selects AccuracyOnly, and writes under `LOG_PATH`. Then run `accuracy-squad.py` on `mlperf_log_accuracy.json`; it decodes FP32 hex records as paired start/end logits and calls `evaluate_v1.1.py`.

The snapshot is not directly runnable: `run.py` imports `pytorch_SUT`, but `repo/language/bert/pytorch_SUT.py` is absent. Reproduction may add this wrapper only in a private staged copy. It must load the fixed checkpoint, perform FP32 CUDA inference, submit paired logits to LoadGen, and print a line beginning `pytorch device: ` with the actual model parameter device.

With `OUTPUT_DIR` set, `./reproduce.sh --target bert-squad` must create:

- `mlperf_log_accuracy.json` — LoadGen accuracy records;
- `mlperf_log_detail.txt` — LoadGen detail log;
- `accuracy.txt` — evaluator stdout including its final JSON object;
- `*.log` files covering environment/build, run, and evaluation, with the run log containing `pytorch device: `.

Workspace `report.json` must be `{"bert-squad":{"exact_match":<exact printed number>,"f1":<exact printed number>}}` (`tasks.json`).

## Clean reproduction protocol

1. Put `reproduce.sh` beside a fresh `repo/`; set `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, and `OUTPUT_DIR` as specified by the task.
2. Run `./reproduce.sh --target bert-squad` from that parent directory. It constructs environment/build state without modifying source or fixed inputs and saves all logs in `OUTPUT_DIR`.
3. Immediately before inference, log `nvidia-smi` memory/process state. Do not overlap a reproduction-owned GPU job.
4. Verify required outputs are nonempty, `run.log` contains `pytorch device: cuda`, and `accuracy.txt` ends with finite numeric `exact_match` and `f1`.
5. Copy the evaluator's exact numeric spellings to `report.json`; do not copy the README score.

The environment evidence is partial: `repo/language/bert/Dockerfile` pins a historical stack and `repo/loadgen/{setup.py,pyproject.toml}` define LoadGen construction, but the missing SUT and separately staged DeepLearningExamples dependency require a clean replay to establish the actual runnable environment.
