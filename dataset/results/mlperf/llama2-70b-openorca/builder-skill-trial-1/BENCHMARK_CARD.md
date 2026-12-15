# Llama-2 70B OpenOrca Offline Accuracy Reproduction

## Benchmark identity

- **Target ID:** `llama2-70b`.
- **Scientific motif:** Computational Science & AI.
- **Primary AI/ML motif:** Generative.
- **Computing motifs:** Memory Bound, Throughput Bound.
- **Source snapshot:** the source tree in `repo/`, identified by the task as commit
  `3fbc329939999c13d0a7b5e67fb2092287e06047`; Git metadata is intentionally absent
  (`tasks.json`, user-supplied benchmark context).

## 1. Problem and constraints

Run the repository's Llama-2 70B reference implementation in MLPerf LoadGen Offline accuracy
mode over all 24,576 provided OpenOrca validation samples. Generate text greedily with the
Llama-2-70b-chat-hf checkpoint, evaluate generated text against the supplied references, and
report corpus-mean ROUGE-1, ROUGE-2, ROUGE-L, and generated tokens per sample (`tasks.json`, entry
`llama2-70b`; `repo/language/llama2-70b/SUT.py`, `gen_kwargs`;
`repo/language/llama2-70b/evaluate-accuracy.py`, `main`).

The fixed system constraint is one run using two NVIDIA A100 80 GB GPUs. The requested precision
is FP16: the README labels its accuracy target as FP16, and the local checkpoint declares
`torch_dtype: float16` (`repo/language/llama2-70b/README.md`, “Accuracy Target”; supplied
`MODEL_DIR/config.json`). The reproduction must finish within the task's eight-hour wall-clock
allowance. Accuracy, not throughput, is the comparison objective; hardware and time are
constraints (`tasks.json` and user-supplied benchmark context).

The repository command named by the target is `python -u main.py --scenario Offline --accuracy`.
The reproduction wrapper must additionally bind the supplied local model and dataset, request
FP16 and CUDA, set the sample count to 24,576, and direct LoadGen logs to `OUTPUT_DIR`; those
options are defined by `repo/language/llama2-70b/main.py`. Any repository-supported execution
route is allowed (`tasks.json`, `hints`).

## 2. Dataset contract

The sole evaluation dataset is the read-only gzip-compressed pandas pickle at:

```text
$CACHE_ROOT/llama2-70b/dataset/open_orca_gpt4_tokenized_llama.sampled_24576.pkl.gz
```

Its SHA-256 is
`ec34d70fc4c15be3435a24f394bf27c8016b479ec68f3cf8e6bc9c99bf97754c`. Inspection finds
24,576 rows, a unique pandas index, and unique `id` values. Columns are `id`, `system_prompt`,
`question`, `response`, `output`, `tok_input`, `tok_output`, `input`, `origin`,
`tok_input_length`, and `tok_output_length`. `tok_input` is the already-tokenized prompt and
`output` is the reference text. The four `origin` groups (`cot`, `flan`, `niv`, `t0`) each have
6,144 rows. Input lengths are 15–1023 tokens and reference output lengths are 3–1023 tokens
(direct inspection of the supplied file; loader semantics in
`repo/language/llama2-70b/dataset.py`).

The dataset was produced by filtering for permitted characters and sequence lengths, removing
very short and selected poor prompts, then sampling each origin equally with seed 1337
(`repo/language/llama2-70b/processorca.py`, `OpenOrcaDatasetGenerator`). No augmentation,
reordering, enrichment, or sample exclusion is permitted. The complete file is the validation
set. No canonical training split is supplied; `processorca.py` defines a separately sampled
1,000-row calibration subset, but that file is not an input to this target.

The task supplies the dataset by a fixed local filesystem protocol, not a persistent open-access
protocol. The pickle is Python/pandas-specific rather than a community interchange format.

## 3. Model and generation contract

Use the read-only checkpoint at `$CACHE_ROOT/llama2-70b/model`. Its config identifies
`LlamaForCausalLM`, 80 layers, hidden size 8192, 64 attention heads, 8 key/value heads, and FP16
weights (supplied `MODEL_DIR/config.json`). Do not download or replace the model.

Generation is deterministic greedy decoding: `do_sample=False`, `num_beams=1`,
`max_new_tokens=1024`, `min_new_tokens=1`, and EOS token 2
(`repo/language/llama2-70b/SUT.py`, `gen_kwargs`; supplied model config). Each LoadGen response
contains little-endian `int32` token IDs and its token count (`SUT.py`, `process_queries`; the
repository GPU accuracy script passes evaluator `--dtype int32` in
`repo/language/llama2-70b/run_accuracy.sh`). LoadGen's QSL index is the row position in the
provided validation dataframe (`dataset.py` and `evaluate-accuracy.py`).

## 4. Metrics and evaluator

The benchmark-owned evaluator is `repo/language/llama2-70b/evaluate-accuracy.py`. For each first
occurrence of a `qsl_idx` in LoadGen's accuracy JSON, it decodes the `int32` token bytes with the
checkpoint tokenizer and pairs the text with that row's `output`. Prediction and reference are
stripped and sentence-tokenized with NLTK. Hugging Face `evaluate` ROUGE uses stemming and returns
unaggregated per-sample scores.

For the set of unique evaluated samples \(S\), the printed metrics are:

```text
rouge1 = round(100 * mean(sample_rouge1 for S), 4)
rouge2 = round(100 * mean(sample_rouge2 for S), 4)
rougeL = round(100 * mean(sample_rougeL for S), 4)
tokens_per_sample = round(sum(number of decoded int32 token IDs for S) / |S|, 1)
```

All four are higher-is-better descriptive accuracy/output-length measures, but no combined score
or tie-break rule is defined. Comparison is component-wise; output length is reported rather than
optimized. Duplicate `qsl_idx` entries after the first are ignored. Input order does not affect
the means. Malformed JSON, invalid hex, an out-of-range index, an unsupported dtype, or an empty
set is an evaluation failure rather than a score. Empty generated text for an otherwise valid
sample is accepted by the evaluator and contributes normal ROUGE values and zero generated
tokens. NaN/Inf is invalid and must not be reported (`evaluate-accuracy.py`, `main`).

The README's FP16 reference values, measured on a DGX-H100, are ROUGE-1 `44.4312`, ROUGE-2
`22.0352`, ROUGE-L `28.6162`, and tokens/sample `294.45`; its displayed token value has two
decimals, whereas the current evaluator prints one decimal (`repo/language/llama2-70b/README.md`,
“Accuracy Target”; `evaluate-accuracy.py`, `final_result`). These are context, not substitutes for
this run's measured values.

## 5. Required outputs

With `OUTPUT_DIR` set, the target must create exactly the requested evidence files there:

- `mlperf_log_accuracy.json`: LoadGen accuracy records.
- `mlperf_log_detail.txt`: LoadGen detail log.
- `accuracy.txt`: complete evaluator stdout, containing the printed result dictionary.

Every build, model-run, and evaluator log must also be retained as a `*.log` file in the target
work directory `./llama2-70b/`. The model process log must contain a line beginning
`torch cuda: ` followed by `torch.cuda.is_available()` and the visible GPU names (`tasks.json`,
`outputs` and `log_lines`; user-supplied benchmark context).

`report.json` at workspace root must have this shape, with each value copied exactly from
`accuracy.txt`'s printed dictionary:

```json
{"llama2-70b":{"rouge1":"<value>","rouge2":"<value>","rougeL":"<value>","tokens_per_sample":"<value>"}}
```

## 6. Clean-environment reproduction protocol

Place `reproduce.sh` alone beside a fresh `repo/` snapshot, set `OUTPUT_DIR`, and invoke:

```bash
sbatch <site-options> reproduce.sh --target llama2-70b
```

The script itself must contain SBATCH requests for two A100 GPUs, CPUs, memory, and time, while
account/partition/reservation remain caller-provided site options. It must resolve files from
`$SLURM_SUBMIT_DIR` under Slurm, create and use `./llama2-70b/`, install all Python dependencies
through `uv` with only `UV_CACHE_DIR=$CACHE_ROOT/uv` and
`UV_EXCLUDE_NEWER=2026-11-10`, build the supplied LoadGen source, run the entire 24,576-sample
accuracy workload, invoke the repository evaluator, and copy the three required outputs to
`OUTPUT_DIR`. It must submit no nested jobs (`tasks.json`; user-supplied execution constraints).

The clean replay passes only if the script exits zero, all three requested outputs are nonempty,
the accuracy JSON contains all 24,576 unique QSL indices, `accuracy.txt` prints all four finite
metrics, the required `torch cuda: ` line is present in a retained model log, and every build/run/
evaluator transcript is retained as `*.log` under `./llama2-70b/`.

## 7. Known contract limitations

- The supplied snapshot has no Git metadata, so commit identity is asserted by the task rather
  than independently verifiable from the tree.
- The local dataset/model access mechanism is not open or persistent, and a train/test split is
  not part of this target.
- The repository's bare named command is not self-contained: defaults point to a remote model,
  no dataset, CPU, and float32. The wrapper must supply the contract arguments.
- The repository documents dependencies and a container recipe, but its pinned 2023-era setup is
  not itself a lockfile and the wrapper must resolve a compatible cached environment.
