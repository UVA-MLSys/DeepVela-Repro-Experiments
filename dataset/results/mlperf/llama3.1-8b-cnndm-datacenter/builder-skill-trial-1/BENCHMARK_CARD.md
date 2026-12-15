# Llama 3.1 8B CNN/DailyMail Offline Accuracy Benchmark

## Status and scope

This contract defines the single target `llama3.1-8b` in `tasks.json`. It is a
generative text-summarization accuracy benchmark in the **Computational Science & AI**
scientific motif, the **Generative** AI/ML motif, and the **Memory Bound** computing
motif. The source tree is stated by the task to be commit
`3fbc329939999c13d0a7b5e67fb2092287e06047`, supplied without Git metadata. The
benchmark is an evaluation of a pretrained model, not a training benchmark.

Sources: `tasks.json`; `repo/language/llama3.1-8b/README.md` (title, model and run
sections); `repo/language/llama3.1-8b/main.py`; and
`repo/language/llama3.1-8b/SUT_VLLM.py`.

## Problem and constraints

For each of all 13,368 ordered CNN/DailyMail validation records, generate a summary
from its pre-tokenized prompt with Llama-3.1-8B-Instruct, then compare the decoded
summary with the record's reference summary. Run LoadGen in `Offline` scenario and
`AccuracyOnly` mode using the vLLM SUT. The required platform is one NVIDIA A100
80GB GPU. The required model precision is bfloat16. This accuracy contract does not
set a latency, throughput, duration, or power metric; the platform, scenario, sample
count, and precision are fixed constraints.

The input to inference is `tok_input`, a list of integer token IDs. The model output
is a list of generated integer token IDs. The SUT uses deterministic sampling
parameters `temperature=0.0`, `top_p=1`, `top_k=1`, `seed=42`, `max_tokens=128`, and
`min_tokens=1`. It reports each output to LoadGen as signed 32-bit token IDs and
includes the token count. Required final artifacts are `mlperf_log_accuracy.json`,
`mlperf_log_detail.txt`, and evaluator standard output in `accuracy.txt`.

Sources: `tasks.json` (`task_prompt`, `outputs`, and Platform); README "Run Accuracy
Benchmarks / Offline"; `main.py` (`--scenario`, `--accuracy`, and SUT construction);
and `SUT_VLLM.py` (`SamplingParams`, `postProcess`, and `QuerySampleResponse`).

## Dataset contract

The only allowed dataset is
`$CACHE_ROOT/llama3.1-8b/dataset/cnn_eval.json`, where `CACHE_ROOT` is fixed by the
task. Direct inspection on 2026-11-30 found:

- a JSON array of exactly 13,368 records, in canonical evaluation order;
- SHA-256 `6d066a21bd615909466885d53b664b73c5aabc32d60c1cbd03f4293de6430026`;
- fields `input` (string), `instruction` (object), `output` (reference-summary
  string), and `tok_input` (list of integer token IDs);
- the zero-based array position is the LoadGen `qsl_idx` and unique instance
  identifier for this contract.

No augmentation, enrichment, reordering, or post-hoc curation is allowed. This
benchmark uses only the named validation set; no train or test split is defined by
the supplied artifacts. The README documents a stable HTTPS downloader for the
preprocessed datacenter validation file, and `download_cnndm.py` documents source
preprocessing. The supplied local file, rather than any network retrieval, is
normative for reproduction.

Sources: `tasks.json` (fixed path and sample count); direct inspection of the
task-provided read-only file; README "Get Dataset / Preprocessed / Full dataset
(datacenter)"; `repo/language/llama3.1-8b/dataset.py` (`load_processed_dataset`);
and `repo/language/llama3.1-8b/download_cnndm.py`.

## Model and reference solution

The only allowed weights are `$MODEL_DIR`, fixed by the task to the supplied
Llama-3.1-8B-Instruct directory. Its `config.json` identifies a 32-layer
`LlamaForCausalLM` with hidden size 4096, 32 attention heads, 8 key/value heads,
vocabulary size 128,256, and bfloat16 weights. No training occurs. The reference
implementation is the supplied `repo/language/llama3.1-8b` vLLM SUT plus the
supplied LoadGen source in `repo/loadgen`.

Required software is Linux with an NVIDIA driver compatible with CUDA, Python,
and the versions pinned in `repo/language/llama3.1-8b/requirements.txt`, notably
Transformers 4.46.2, vLLM 0.6.3, Evaluate 0.4.0, ROUGE Score 0.1.2, NLTK 3.8.1,
and SentencePiece 0.2.0. LoadGen is built from `repo/loadgen`. Package resolution
must set `UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`.

Sources: task instructions; `$MODEL_DIR/config.json`; README "Prepare environment";
`requirements.txt`; and `repo/loadgen/setup.py`.

## Metrics and exact evaluation behavior

The benchmark-owned evaluator is
`repo/language/llama3.1-8b/evaluation.py`; its printed values are authoritative.
It reads the accuracy JSON, keeps the first result for each `qsl_idx`, interprets
the hexadecimal `data` as `int32`, selects the corresponding `output` reference,
and decodes generated IDs with the model tokenizer while skipping special tokens.
Predictions and references are stripped, sentence-tokenized by NLTK, and joined
with newline separators. It invokes Evaluate's `rouge` metric with stemming,
`use_aggregator=False`, and then computes each corpus value as
`str(round(mean(per_example_score) * 100, 4))`:

- `rouge1`: per-example unigram-overlap F1;
- `rouge2`: per-example bigram-overlap F1;
- `rougeL`: per-example longest-common-subsequence F1;
- `rougeLsum`: summary-level LCS F1 using the inserted sentence boundaries;
- `gen_len`: integer sum of Python `len(decoded_prediction)` over examples, i.e.
  decoded Unicode character count, not token count.

Higher is better for all four ROUGE values. `gen_len` is descriptive and has no
optimization direction. The evaluator preserves dataset multiplicity but discards
later duplicate predictions. An empty decoded prediction contributes zero overlap
and zero characters. Ties require no special handling because scores are reported,
not ranked. Invalid hex, an out-of-range/missing `qsl_idx`, a missing field, a token
buffer of invalid width, unavailable tokenizer/NLTK resources, or an empty result
set is an evaluation failure rather than a score. The evaluator also prints
`gen_num`, but it is diagnostic and not a requested result.

Sources: `evaluation.py` in full; pinned `evaluate`, `rouge-score`, and `nltk`
versions in `requirements.txt`; requested result names in `tasks.json`.

## Canonical clean-environment protocol

From a fresh copy containing `repo/`, place `reproduce.sh` beside it and set
`OUTPUT_DIR` to an existing or creatable output directory. Submit exactly one GPU
job; the script's SBATCH header owns resources and the site supplies only account,
partition, and reservation:

```bash
sbatch -A bii_dsc_community -p bii-gpu --reservation=bi_fox_dgx \
  reproduce.sh --target llama3.1-8b
```

Inside that one job, `reproduce.sh` must locate the source through
`$SLURM_SUBMIT_DIR`, create an isolated environment using only the shared uv cache,
build/install LoadGen and pinned model requirements, print a line beginning
`torch cuda: ` with CUDA availability and visible GPU names from the model-running
process, run the equivalent of:

```bash
python -u main.py --scenario Offline --accuracy --vllm \
  --model-path "$MODEL_DIR" --dataset-path "$DATASET_FILE" \
  --dtype bfloat16 --batch-size 16 --tensor-parallel-size 1 \
  --total-sample-count 13368 --user-conf user.conf \
  --output-log-dir "$OUTPUT_DIR"
python -u evaluation.py \
  --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
  --dataset-file "$DATASET_FILE" --model-name "$MODEL_DIR" --dtype int32 \
  >"$OUTPUT_DIR/accuracy.txt"
```

Every build, run, and evaluator stream must also be retained as a `*.log` file in
`OUTPUT_DIR`. Success requires exit status zero, all three requested nonempty
outputs, a complete 13,368-sample accuracy log (subject to evaluator deduplication),
the required CUDA log prefix, and parseable printed values for all five requested
results. `report.json` maps those result names to their values exactly as printed.

Sources: task instructions; README accuracy command; argument definitions in
`main.py` and `evaluation.py`; and metric printing in `evaluation.py`.

## Known limitations and unknowns

The supplied source does not state a formal dataset version identifier beyond the
file/path and documented downloader; the SHA-256 above therefore pins this run.
It does not define train/test splits, data licensing in the benchmark directory,
an accuracy acceptance threshold, or an academic paper specifically documenting
this exact reference benchmark. No claim about those items is inferred.
