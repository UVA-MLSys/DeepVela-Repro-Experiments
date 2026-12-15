# Edge-Agentic BFCL v4 Single-Turn Accuracy Benchmark

## Identity and scope

- **Target ID:** `edge-agentic` (`tasks.json`, entry `edge-agentic`).
- **Source snapshot:** repository source tree corresponding to commit
  `d3c57f2eba127c819e5a8fd83101d9e5f4e15fce`, supplied without Git metadata
  (task prompt).
- **Scientific motif:** Computational Science & AI.
- **Primary AI/ML motif:** Reasoning & Generalization (structured function/tool-call
  correctness).
- **Computing motif:** Memory Bound for model serving; the scored run is accuracy-only.

This contract governs only the finalized BFCL v4 **single-turn** accuracy run. The
optional multi-turn and performance workloads described in the example README are
out of scope (`repo/examples/11_Edge_Agentic_Example/README.md`, Steps 2, 3, and 5).

## Problem and constraints

Serve the supplied Qwen3.6-27B Q4_K_M GGUF with an OpenAI-compatible llama.cpp
`llama-server`, then issue approximately 995 sampled BFCL v4 single-turn prompts.
For each prompt the model must either emit the correct structured function call(s),
including function names and arguments, or correctly refrain from a call for an
irrelevance/hallucination example. This is specified by the example overview and
Step 2 (`repo/examples/11_Edge_Agentic_Example/README.md`) and implemented by the
dataset adapter (`repo/src/inference_endpoint/dataset_manager/predefined/bfcl_v4/__init__.py`,
`BFCLv4`) and scorer (`repo/src/inference_endpoint/evaluation/bfcl_v4_scorer.py`,
`BFCLv4Scorer`).

Fixed constraints:

- Hardware: one NVIDIA A100 80 GB GPU (task prompt).
- Model input: `MODEL_FILE`, the supplied Qwen3.6-27B Q4_K_M GGUF (task prompt).
- Server settings: context 32768, one parallel slot, reasoning off, flash attention
  on, all layers GPU-offloaded, seed 42, host port 8080. The exact flags are in
  `repo/examples/11_Edge_Agentic_Example/README.md`, “Starting a model server.”
- Client/model settings: temperature 0, seed 42, maximum 1024 new tokens; one worker,
  one connection, no warmup connection (`online_edge_full_run.yaml`, `model_params`
  and `settings.client`).
- Sampling: `non_live` 62%, `live` 10%, `hallucination` 10%; subsets of at most 25
  examples are included in full; data-loader seed 42; one repeat
  (`online_edge_full_run.yaml`, accuracy dataset block and runtime settings).
- Mode: `--accuracy-only`, which skips performance and enforces single-worker,
  single-connection deterministic ordering (example README, Step 2).
- Dependency resolution uses the supplied `UV_CACHE_DIR` only and
  `UV_EXCLUDE_NEWER=2026-11-10` (task prompt and target hint).

Power, throughput, and latency are not scored and have no acceptance bounds. The
run is bounded by the Slurm allocation declared in `reproduce.sh`.

## Dataset contract

The input is BFCL v4 single-turn data from the `non_live`, `live`, and
`hallucination` categories. Raw examples contain an identifier, nested question
messages, function descriptions, and separate possible answers. The adapter emits
the columns `messages`, `tools`, `tool_choice`, `ground_truth`, `func_description`,
`subset`, and `sample_id` (`repo/src/inference_endpoint/dataset_manager/predefined/bfcl_v4/__init__.py`,
`COLUMN_NAMES`, `_build_messages_from_question`, and `_load_ground_truth`). Each
sample is identified by `sample_id`, while runtime UUID-to-row mappings are saved
in the report directory.

The adapter first supports a hosted, SHA-256-pinned parquet, but its URI is unset
in this snapshot. Therefore the normal fallback builds the dataset from the
installed `bfcl-eval` package data. The local fallback is explicitly not checked
against the hosted parquet hash (`BFCLv4.SINGLE_TURN_SHA256` and adjacent comments).
The package version is resolved by `repo/uv.lock`; the reproduction preserves that
lock. There is no training or validation phase: this is an evaluation-only sampled
test workload. The three evaluation categories are disjoint by their declared BFCL
subset names (`CATEGORY_MAP`). No augmentation or enrichment is allowed.

## Metrics and edge cases

The benchmark-owned evaluator is `BFCLv4Scorer` in
`repo/src/inference_endpoint/evaluation/bfcl_v4_scorer.py`; it uses `bfcl-eval`'s
AST checker for live/non-live calls, native structured-call absence for
hallucination examples, and structured-call presence for relevance examples.
Per-example scores are binary, 1 for correct and 0 otherwise.

- **`overall_accuracy`** = 100 times the arithmetic mean of all issued example
  scores. An issued sample without a completed response is padded with score 0.
- **`normalized_single_turn_score`** = 100 times the unweighted mean of the
  available `non_live`, `live`, and `hallucination` category scores.
- `live` is a sample-count-weighted mean of its subset accuracies.
- `non_live` first averages the `simple_*` subset accuracies into one component,
  then takes an unweighted mean of that component and its other present subsets.
- `hallucination` is the unweighted mean of its present subset accuracies.

All reported headline values are rounded to two decimal places. Duplicate complete
events for one UUID are dropped. Invalid output/ground-truth JSON, malformed calls,
and missing completions score zero; an empty expected call list is correct only
when no call is made. A wholly empty run reports both metrics as `0.0`. These rules
are implemented in `BFCLv4Scorer._score_ast`, `score`, and `_zero_breakdown`.
There are no threshold, tie, NaN, or multi-objective selection rules: compare each
higher-is-better metric directly, and report both.

## Reference solution and outputs

The reference solution is the supplied Qwen3.6-27B Q4_K_M model served through
llama.cpp with the settings above, queried by this source snapshot's
`inference-endpoint` CLI and scored by `BFCLv4Scorer`. The example README reports
an informative prior overall accuracy of 86.23%, but the deliverable values are the
values measured by this reproduction, not copied reference values.

Required `OUTPUT_DIR` files (`tasks.json`):

- `accuracy_results.json`: copied byte-for-byte from the run report's
  `accuracy/accuracy_results.json`;
- `config.yaml`: copied from the resolved report configuration;
- `llama-server.log`: complete server standard output/error.

Every build, run, and evaluator log is also retained as `*.log` in `OUTPUT_DIR`.
`report.json` maps the target ID to the two values exactly as represented in the
scorer JSON.

## Clean reproduction protocol

Place `reproduce.sh` beside a fresh copy named `repo`, export the task-provided
`MODEL_FILE`, `UV_CACHE_DIR`, and `OUTPUT_DIR`, and submit the script as one GPU
job, for example:

```bash
sbatch -A bii_dsc_community -p bii-gpu --reservation=bi_fox_dgx \
  reproduce.sh --target edge-agentic
```

The script's SBATCH header supplies GPU, CPU, memory, and time requests. Under
Slurm it resolves files from `SLURM_SUBMIT_DIR`, installs the locked project with
the `bfcl` extra using the shared cache and resolution cutoff, obtains or builds a
CUDA-capable `llama-server` without modifying the input repository, starts it with
the fixed settings, waits for readiness, runs exactly:

```bash
inference-endpoint benchmark from-config \
  --config online_edge_full_run.yaml --accuracy-only
```

It then locates the report, copies required outputs, extracts the two metric values,
and exits nonzero if any required artifact is absent. The model file and source
repository are treated read-only. Software details are Python 3.12+ and the locked
dependencies (`repo/README.md`, Quick Start; `repo/pyproject.toml`; `repo/uv.lock`).
The exact llama.cpp binary source/version available under the permitted input and
cache boundary remains an execution-time dependency; the example's validated
llama.cpp commit is `cfff1fc` (example README, “Starting a model server”).

