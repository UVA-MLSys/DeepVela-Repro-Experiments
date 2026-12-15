# GPT-J CNN/DailyMail Offline Accuracy Benchmark

## Scope and identity

- **Target ID:** `gpt-j` (`tasks.json`, entry `gpt-j`).
- **Source snapshot:** the supplied `repo/` tree is stated to be commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`, without Git metadata
  (`prompt.md`, opening paragraph).
- **Scientific motif:** Computational Science & AI. **Primary AI/ML motif:**
  Generative (abstractive text summarization). The use case is identified as text
  summarization in `repo/language/gpt-j/DATASETS_MODELS.md`.
- **Purpose:** reproduce the accuracy output of the supplied GPT-J reference
  implementation, not a performance or energy comparison (`tasks.json`,
  `task_prompt`; `repo/language/gpt-j/README.md`, "Running the Benchmark" and
  "Evaluate accuracy run").

## 1. Problem specification and constraints

For each supplied CNN/DailyMail validation article, generate an abstractive summary
with the supplied fine-tuned GPT-J-6B causal language model. The source article is
embedded in the instruction template defined by `PROMPT_DICT["prompt_input"]`; the
reference summary is the record's `output` field
(`repo/language/gpt-j/dataset.py`, `PROMPT_DICT` and `Dataset.__init__`).

The required run is:

```text
scenario = Offline
mode = AccuracyOnly
device = one NVIDIA A100 80GB GPU
precision = float32
beam size = 4
maximum examples = 13,368 (the complete supplied validation file)
max input tokens = 1,919, left padding, truncation enabled
min new tokens = 30
max new tokens = 128
early stopping = true
```

Evidence: `prompt.md`, Platform and input declarations; `tasks.json`, `task_prompt`;
`repo/language/gpt-j/main.py`, argument defaults and accuracy mode;
`repo/language/gpt-j/backend_PyTorch.py`, `gen_kwargs` and tokenizer construction;
and `repo/language/gpt-j/dataset.py`, `encode_samples`.

No latency, throughput, or power result is part of this target. Offline is the
LoadGen scenario, while the requested values are accuracy and generation-volume
statistics (`tasks.json`, `results`). A valid replay must emit a log line beginning
`pytorch device: ` and must show that model parameters are on CUDA (`tasks.json`,
`log_lines`; `task_prompt`, `--gpu`).

## 2. Data contract

The only benchmark dataset input is the read-only JSON file at `DATASET_FILE`, set
by the task environment to `$CACHE_ROOT/gpt-j/data/cnn_eval.json` (`prompt.md`,
input declarations). Its observed SHA-256 is
`e4d0fa722660e8b32b0740b97bb3a8d64640a02e72b8b565c5e6578470e8514f`.

It is a UTF-8 JSON array of exactly 13,368 objects. Each object has these string
fields:

| Field | Meaning | Use |
|---|---|---|
| `instruction` | summarization instruction | substituted into `{instruction}` |
| `input` | source news article | substituted into `{input}` |
| `output` | reference summary | evaluator reference |

Array position is the canonical `qsl_idx`; LoadGen results refer to records by that
zero-based index. This schema and mapping are implemented by
`repo/language/gpt-j/dataset.py` and `repo/language/gpt-j/evaluation.py`. The source
is documented as Hugging Face `cnn_dailymail` in
`repo/language/gpt-j/DATASETS_MODELS.md`; `repo/language/gpt-j/download_cnndm.py`
is the repository preprocessing/download implementation.

This benchmark fixes only the supplied validation split. No train or test split is
included in the benchmark input, and augmentation, enrichment, record reordering,
or post-hoc curation is not allowed. The file is read-only (`prompt.md`, Inputs).

## 3. Model and generation contract

`MODEL_DIR` is the supplied read-only, fine-tuned checkpoint directory
`$CACHE_ROOT/gpt-j/model` (`prompt.md`; `tasks.json`). Its `config.json` identifies
`GPTJForCausalLM`, 28 layers, hidden size 4,096, 16 attention heads, vocabulary size
50,401, and `torch_dtype: float32`. The observed SHA-256 values are:

- `config.json`: `43a94a6292f86aa1bb3bc4833e6ac105d42155d76046d44cc2e2b068e75aaf77`
- `pytorch_model.bin.index.json`: `c01f776a2421de3c83a3c915eee91ce272d7bd26a557d2e5984753866363fe4b`

The repository loads weights with `AutoModelForCausalLM.from_pretrained`, moves the
model to `cuda:0` under `--gpu`, and returns only tokens generated after the input
sequence (`repo/language/gpt-j/backend_PyTorch.py`, `SUT_base`). The tokenizer is
the GPT-J/GPT-2 tokenizer, slow implementation, with EOS used for padding and left
padding (`dataset.py`, `tokenizer_GPTJ.py`, and `backend_PyTorch.py`).

## 4. Metrics and evaluator behavior

The benchmark-owned evaluator is the supplied
`repo/language/gpt-j/evaluation.py`. It consumes the LoadGen accuracy JSON and the
fixed dataset file. For each metric below, higher is better except `gen_len` and
`gen_num`, which are descriptive integrity statistics rather than quality metrics.

1. The evaluator keeps the first accuracy-log item for each distinct `qsl_idx` and
   discards later duplicates.
2. It interprets each item's hexadecimal `data` bytes as a native NumPy `int64`
   token vector (unless explicitly invoked with `--dtype int32`; this benchmark
   uses the default `int64`).
3. It decodes with the GPT-J tokenizer while skipping special tokens, strips outer
   whitespace, sentence-tokenizes predictions and references with NLTK, and joins
   sentences with newlines.
4. It calls Hugging Face Evaluate's `rouge` metric with `use_stemmer=True` and
   `use_aggregator=False`. For each of `rouge1`, `rouge2`, `rougeL`, and
   `rougeLsum`, the reported value is
   `str(round(100 * arithmetic_mean(per_example_scores), 4))`.
5. `gen_len` is the NumPy sum of Python character counts of the postprocessed
   prediction strings. `gen_num` is the number of deduplicated predictions.

Evidence: `repo/language/gpt-j/evaluation.py`, `postprocess_text` and `main`.
ROUGE-1 and ROUGE-2 measure unigram and bigram overlap; ROUGE-L uses longest-common-
subsequence overlap within each summary; ROUGE-Lsum applies summary-level LCS after
sentence boundary insertion. The evaluator's `rouge_score` implementation determines
tokenization, stemming, and F-measure details (`repo/language/gpt-j/requirements.txt`;
`evaluation.py`).

Edge behavior is fixed by the evaluator: missing or malformed JSON, invalid hex,
out-of-range `qsl_idx`, token buffers with invalid byte length, and unavailable NLTK
or Evaluate assets are errors; they are not assigned a score. Missing indices are
not synthesized, so a valid full run must have `gen_num == 13368`. An empty result
list would make ROUGE means undefined (`nan`) and is invalid for this target. Ties
need no special handling because no ranking or selection is performed.

The README gives reference fp32, beam-4 full-validation values of ROUGE-1 42.9865,
ROUGE-2 20.1235, and ROUGE-L 29.9881
(`repo/language/gpt-j/README.md`, "Reference Model - ROUGE scores"). It does not
state reference values for ROUGE-Lsum, `gen_len`, or `gen_num`; all six deliverable
values must be taken exactly from the reproduced evaluator stdout.

## 5. Reference command, environment, and outputs

The conceptual source commands are (`repo/language/gpt-j/README.md`, "Running the
Benchmark" and "Evaluate accuracy run"):

```bash
python main.py --scenario=Offline --accuracy --gpu \
  --model-path="$MODEL_DIR" --dataset-path="$DATASET_FILE" --max_examples=13368
python evaluation.py \
  --mlperf-accuracy-file="$OUTPUT_DIR/mlperf_log_accuracy.json" \
  --dataset-file="$DATASET_FILE"
```

The canonical executable protocol is `./reproduce.sh --target gpt-j`. It must run
from a clean copy beside `repo/`, locate that copy through `$SLURM_SUBMIT_DIR` when
under Slurm, build LoadGen, create its environment using only
`UV_CACHE_DIR=$CACHE_ROOT/uv` and `UV_EXCLUDE_NEWER=2026-11-10`, perform generation,
run the evaluator, and write all requested files without submitting another job.
Its Slurm header must request one A100 plus CPU, memory, and time resources
(`prompt.md`, deliverable and Slurm protocol).

Required files in `OUTPUT_DIR` (`tasks.json`, `outputs`) are:

- `mlperf_log_accuracy.json` — LoadGen accuracy records;
- `mlperf_log_detail.txt` — LoadGen detail log;
- `accuracy.txt` — evaluator stdout, including the printed result dictionary.

Every build, run, and evaluator log is retained as `*.log` under the target working
directory. `report.json` maps `gpt-j` to the six values exactly as printed in
`accuracy.txt` (`prompt.md`, deliverable).

The repository README specifies Python 3.9, a historical PyTorch 2.0 nightly,
Transformers/Datasets/Evaluate/Accelerate/SimpleJSON/NLTK/rouge_score, and LoadGen
build instructions (`repo/language/gpt-j/README.md`, "Setup Instructions" and
"Build Loadgen"). The source requirements are not version-pinned. The clean replay
therefore records the versions it resolves and treats the measured replay—not the
three rounded README values—as authoritative for `report.json`.

## 6. Clean replay acceptance criteria

A replay passes this contract only if:

- it exits successfully on one A100 80GB and the run log contains
  `pytorch device: ` identifying a CUDA parameter device;
- the LoadGen accuracy file has exactly one usable result per each of the 13,368
  fixed dataset indices after evaluator deduplication;
- all three required output files exist and are nonempty;
- the evaluator prints all six named results, with `gen_num` equal to 13,368;
- `report.json` copies those printed representations exactly; and
- a clean-copy replay needs no artifact produced by an earlier run outside the
  allowed shared package cache and fixed read-only inputs.

