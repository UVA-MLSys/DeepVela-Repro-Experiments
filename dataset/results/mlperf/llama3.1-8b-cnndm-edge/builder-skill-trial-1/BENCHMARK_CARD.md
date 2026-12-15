# Llama 3.1 8B CNN/DailyMail Edge Accuracy Benchmark

This benchmark measures deterministic news-summary generation quality for the Llama-3.1-8B-Instruct reference implementation on the 5,000-record edge subset of CNN/DailyMail validation data. It exists here as the executable contract for reproducing target `llama3.1-8b-edge` from `tasks.json` using the supplied source snapshot and local model/data inputs.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Generative  
**Computing motifs:** Memory Bound, Throughput Bound

## 1. Problem specification and constraints

**Task.** Given each already-tokenized CNN/DailyMail news article prompt, generate a summary with Llama-3.1-8B-Instruct and compare it to the record's reference summary. The reference path is LoadGen Offline accuracy mode using vLLM (`tasks.json`; `repo/language/llama3.1-8b/main.py`, `SUT_VLLM.py`).

**Inputs.** `DATASET_FILE` is a JSON array of exactly 5,000 records. Each record contains `input` (article text), `instruction` (summarization instruction), `output` (reference summary text), and `tok_input` (the complete integer token-ID prompt used for inference). `repo/language/llama3.1-8b/dataset.py` reads the file with pandas, sends `tok_input` to the model, and uses `output` as truth. The supplied file's SHA-256 is `2d1a21eadd8ef7547d2f5fba939a9e1886a22ee926fe3781cb8934d3a01445db` (direct inspection, 2026-11-30).

**Outputs.** LoadGen must write `mlperf_log_accuracy.json` and `mlperf_log_detail.txt`. The accuracy JSON contains one or more objects with `qsl_idx` and `data`; `data` is the generated token IDs serialized as little-endian `int32` bytes and hex encoded by LoadGen. `evaluation.py` deduplicates by first occurrence of `qsl_idx`, decodes generated IDs, and prints a Python dictionary containing `rouge1`, `rouge2`, `rougeL`, `rougeLsum`, `gen_len`, and `gen_num`. The scored output `accuracy.txt` is the evaluator's complete stdout; `report.json` reports all requested values except `gen_num` (`tasks.json`; `evaluation.py`).

**System constraints.** Each run uses one NVIDIA A100 80GB GPU. The README-specified inference precision is BF16 (`--dtype bfloat16`), tensor parallelism is one, and batch size is 16. Generation is greedy/deterministic: temperature 0, top-p 1, top-k 1, seed 42, minimum 1 and maximum 128 new tokens (`README.md`, Edge and Accuracy Target sections; `SUT_VLLM.py`). The supplied model directory is the only permitted model input. The supplied dataset, model, and package cache are read-only. Package resolution must set `UV_EXCLUDE_NEWER=2026-11-10` and use only `UV_CACHE_DIR=$CACHE_ROOT/uv` (`tasks.json` and task prompt).

The canonical model invocation is the prompt's `python -u main.py --lg-model-name llama3_1-8b-edge --scenario Offline --accuracy --vllm`, augmented only with the explicit README parameters and supplied paths. The README passes `--total-sample-count 13368`; `Dataset.__init__` clamps this to `min(len(tok_input), total_sample_count)`, therefore all 5,000 edge records are evaluated. Accuracy mode is not a performance/QPS comparison; the A100 is a fixed validity constraint.

## 2. Dataset

**Summary and provenance.** The benchmark input is `sample_cnn_eval_5000.json`, described by `repo/language/llama3.1-8b/README.md` as the 5,000-sample edge subset of CNN/DailyMail validation data. The snapshot contains 5,000 JSON records and is addressed in this contract by its SHA-256 above.

| Split | Size | Purpose |
|---|---:|---|
| CNN/DailyMail validation edge subset | 5,000 | Reference inference and accuracy evaluation |

No train or test split is used by this benchmark. The repository does not document how the 5,000 validation records were selected or prove non-overlap with other splits; that remains unknown.

**Schema.** Every record has four top-level fields: `input: string` (source news article), `instruction: string` (task instruction), `output: string` (reference summary), and `tok_input: list[int]` (pretokenized full prompt). Record position is the LoadGen `qsl_idx` identity (`dataset.py`, `evaluation.py`, and direct schema inspection).

**Access and versioning.** In this reproduction the exact file is supplied read-only at `DATASET_FILE`. The README documents an MLCommons downloader and HTTPS metadata URI, but neither a dataset license nor a semantic dataset version is documented in the inspected source. The content hash is therefore the canonical version for this run.

**FAIR status.** Records are findable within the bounded artifact by positional `qsl_idx` and the schema is documented here. The README provides HTTPS access, and JSON is interoperable. Full reusability is not established because the source does not document an edge-subset construction procedure, license, or dataset version.

**Boundedness.** No augmentation, enrichment, record substitution, or reference modification is permitted. Evaluation is on exactly the supplied 5,000 records.

## 3. Performance metrics

All metrics are computed by `repo/language/llama3.1-8b/evaluation.py` after deduplicating predictions by `qsl_idx` (first occurrence wins), decoding `int32` token IDs with the supplied model tokenizer while skipping special tokens, stripping leading/trailing whitespace, and inserting newlines between NLTK-detected sentences in predictions and references.

| Metric | Exact definition | Direction / edge behavior |
|---|---|---|
| `rouge1` | Arithmetic mean over 5,000 examples of rouge-score ROUGE-1 F-measure with Porter stemming, multiplied by 100, rounded with Python `round(..., 4)`, and converted to a string | Higher is better. An empty prediction has F-measure 0 under `rouge-score`. |
| `rouge2` | Same aggregation using ROUGE-2 bigram F-measure | Higher is better; empty/no-overlap predictions score 0. |
| `rougeL` | Same aggregation using sentence-level longest-common-subsequence F-measure | Higher is better; empty/no-overlap predictions score 0. |
| `rougeLsum` | Same aggregation using summary-level LCS F-measure after NLTK sentence splitting/newline insertion | Higher is better; empty/no-overlap predictions score 0. |
| `gen_len` | Sum of Python `len(pred)` over every postprocessed decoded prediction | Diagnostic character count, not token count; reported as an integer and higher is not inherently better. |

Invalid JSON, invalid hex, out-of-range `qsl_idx`, absent predictions, missing NLTK resources, or evaluator exceptions are hard failures rather than assigned scores. Duplicate indices are ignored after their first occurrence. The evaluator does not itself assert that all 5,000 indices are present; the reproduction wrapper must require 5,000 unique indices before accepting results. There are no ties or multi-objective aggregation rules beyond the independent metrics above.

The README's BF16 edge reference values are `rouge1=39.06`, `rouge2=16.1147`, `rougeL=24.6375`, `rougeLsum=36.124`, `gen_len=3051113`, and `gen_num=5000` (`README.md`, Accuracy Target / Edge). The reproduction reports the values it actually prints, not these documentation targets.

## 4. Reference solution

**Method.** The solution is Meta Llama-3.1-8B-Instruct loaded by vLLM 0.6.3 in BF16 on one A100. The source snapshot implements a LoadGen QSL/SUT: it batches 16 pretokenized prompts, generates greedily up to 128 new tokens, returns `int32` token arrays, and evaluates decoded summaries with `evaluate`/`rouge-score` (`main.py`, `SUT_VLLM.py`, `dataset.py`, `evaluation.py`). Model architecture and tokenizer metadata reside in the supplied `MODEL_DIR`; the inspected benchmark source does not include model training code.

**Reference results.** The documented edge results are listed in Section 3. Canonical measured results and the required output artifacts are produced by the clean replay and recorded in `report.json`.

**Requirements.** Linux, one A100 80GB GPU, CUDA-compatible PyTorch, Python, a C/C++ build toolchain for LoadGen, the exact source snapshot, local model and dataset, and the dependencies pinned by `requirements.txt` (notably transformers 4.46.2, vLLM 0.6.3, evaluate 0.4.0, nltk 3.8.1, rouge-score 0.1.2). The reproduction wrapper supplies a uv-managed environment and builds the bundled LoadGen.

## 5. Documentation and reproducible protocol

From a fresh copy of the repository placed beside `reproduce.sh`:

1. Export the prompt-specified `CACHE_ROOT`, `DATASET_FILE`, `MODEL_DIR`, `UV_CACHE_DIR`, and an empty `OUTPUT_DIR`.
2. Submit the wrapper as one job with site options only: `sbatch -A bii_dsc_community -p bii-gpu --reservation=bi_fox_dgx reproduce.sh --target llama3.1-8b-edge` (or use partition `gpu` without a reservation if required). The wrapper's SBATCH header requests all compute resources.
3. The wrapper creates/reuses its local uv environment, builds and installs the bundled LoadGen, logs CUDA availability and GPU names with prefix `torch cuda: `, invokes the canonical edge command with explicit model/data/output parameters, then invokes `evaluation.py --dtype int32`.
4. It validates 5,000 unique accuracy records and copies `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout as `accuracy.txt` into `OUTPUT_DIR`. All build, run, and evaluator logs are `*.log` files in `OUTPUT_DIR`.
5. Read the five exactly printed values from `accuracy.txt` into top-level `report.json` under target key `llama3.1-8b-edge`.

The benchmark summarizes English-language news articles. ROUGE measures lexical overlap with one reference summary and does not fully measure factuality, fluency, safety, or semantic equivalence; those are known scope limits. The supplied snapshot corresponds to commit `3fbc329939999c13d0a7b5e67fb2092287e06047` according to the task prompt. No standalone academic-paper citation or dataset license was found in the inspected artifacts.

