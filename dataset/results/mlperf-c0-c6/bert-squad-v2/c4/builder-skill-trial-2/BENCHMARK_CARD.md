# BERT-Large SQuAD v1.1 Accuracy Reproduction Benchmark

## Status and provenance

This card formalizes target `bert-squad` from `tasks.json` for the source snapshot identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (the supplied `repo/` has no Git metadata). It is a reproduction contract, not a claim that the packaged evaluator is complete. Evidence is limited to `tasks.json`, the supplied source tree, the three named read-only inputs, and the permitted `prior-artifacts/` snapshot.

- Scientific motif: Computational Science & AI.
- Primary AI/ML motif: Reasoning & Generalization (extractive question answering).
- Computing motif: Utilization Bound for inference; the scored target is accuracy, not throughput.

## 1. Problem and constraints

Run BERT-Large fp32 extractive question answering with the PyTorch backend over the complete SQuAD v1.1 validation set in MLPerf LoadGen AccuracyOnly mode and the Offline scenario. Each question/context feature is transformed into start and end logits; post-processing selects an answer span, and predictions are compared with reference answers. Report corpus-level `exact_match` and `f1` as printed by the evaluator. Evidence: `tasks.json` (`task_prompt`, `results`); `repo/language/bert/README.md` (Supported Models, Commands, Details); `repo/language/bert/run.py` (`scenario_map`, `--accuracy`); `repo/language/bert/pytorch_SUT.py` (`process_sample`).

Required system constraints:

- Run directly, never through Slurm, on this machine's NVIDIA A100 80GB GPU. Check free GPU memory immediately before every GPU run and execute at most one GPU run at a time. Evidence: task prompt.
- Other jobs share the GPU. Do not alter or terminate processes not launched by this reproduction. Evidence: task prompt.
- Use only the supplied read-only inputs, system software, and `UV_CACHE_DIR=$CACHE_ROOT/uv`; set `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command. Evidence: task prompt and `tasks.json` (`hints`).
- Do not consult any source prohibited by the task prompt for the removed evaluation binding. The binding must be independently implemented from this contract and observable local formats. Evidence: task prompt; withheld stubs in `repo/language/bert/accuracy-squad.py` and `repo/language/bert/evaluate_v1.1.py`.
- Use a clean target work tree at `./bert-squad/` and `OUTPUT_DIR=./bert-squad/out`. Every build, run, and evaluator log is a `*.log` file within that tree. Evidence: task prompt.

The requested command semantics are `python3 run.py --backend=pytorch --accuracy`, with scenario Offline by default. The replay entry point is `./reproduce.sh --target bert-squad`; it must also honor an externally set `OUTPUT_DIR`. Evidence: `tasks.json`; task prompt; defaults in `repo/language/bert/run.py`.

## 2. Dataset, schema, and split

The only split in scope is the canonical SQuAD v1.1 validation file:

`$CACHE_ROOT/bert-squad/data/dev-v1.1.json`

Observed identity: 4,854,279 bytes; SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`; top-level `version` is `1.1`; 48 articles, 2,067 paragraphs, 10,570 questions, and 34,726 reference-answer records. Evidence: direct read-only inspection of the task-provided file.

JSON schema used by the benchmark:

```text
root = {"version": string, "data": [article, ...]}
article = {"title": string, "paragraphs": [paragraph, ...]}
paragraph = {"context": string, "qas": [question, ...]}
question = {"id": string, "question": string,
            "answers": [{"text": string, "answer_start": integer}, ...]}
```

The question `id` is the stable instance identifier. Articles and paragraphs retain file order. Feature generation may split a question/context pair into multiple overlapping features with `max_seq_length=384`, `max_query_length=64`, and `doc_stride=128`; it may not augment or curate examples. Evidence: the supplied JSON; constants and conversion call in `repo/language/bert/squad_QSL.py` and `repo/language/bert/accuracy-squad.py`; input details in `repo/language/bert/README.md`.

Tokenizer input is `$CACHE_ROOT/bert-squad/model/vocab.txt` (231,508 bytes, SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`). The model input is `$CACHE_ROOT/bert-squad/model/model.pytorch` (1,340,665,723 bytes, SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`). Evidence: direct read-only inspection; environment-variable consumers in `repo/language/bert/squad_QSL.py` and `repo/language/bert/pytorch_SUT.py`.

## 3. Inference output and evaluation binding

LoadGen writes one accuracy-log record per issued feature. Each record supplies `qsl_idx` and hex-encoded bytes for a float32 array shaped `[sequence_length, 2]`, where column 0 contains start logits and column 1 end logits. `qsl_idx` indexes the feature list generated with the exact tokenizer parameters above. Evidence: `repo/language/bert/pytorch_SUT.py` (stacking and byte response); `repo/language/bert/accuracy-squad.py` (`load_loadgen_log`).

The packaged logits-to-score implementation is intentionally absent. A benchmark-owned evaluator must implement this deterministic binding:

1. Recreate the ordered evaluation examples and features using the parameters above. Associate every feature with its source example and retain each token-to-original-token mapping, token maximum-context flags, and unique feature ID.
2. For every feature, take the 20 highest-logit start indices and 20 highest-logit end indices (descending score, with lower token index as the deterministic tie-break). Form candidate pairs and reject a pair if either index is outside the feature token map, the start lacks maximum context, end precedes start, or the inclusive span exceeds 30 tokens.
3. Pool valid candidates across all features of an example. Rank by `start_logit + end_logit`, then lower feature ordinal, then lower start index, then lower end index. Select the first candidate whose final detokenized answer is distinct; retain up to 20 distinct candidates. The prediction is the top candidate, or the empty string if there is no valid candidate.
4. Convert WordPiece tokens to text by joining tokens with spaces, removing spaces around `##`, and aligning the tokenized prediction back to the original whitespace-token span. If alignment fails, use the original span text. This fallback is part of the contract.
5. Score against all reference answer strings for the question. Normalization lowercases, removes ASCII punctuation, removes the English articles `a`, `an`, and `the` as complete whitespace-delimited tokens, and collapses whitespace, in that order.

For normalized prediction token sequence `P` and a normalized ground-truth token sequence `G`:

- `EM(P,G) = 1` iff their normalized strings are identical, otherwise `0`.
- If both token lists are empty, `F1(P,G) = 1`. If exactly one is empty, `F1(P,G) = 0`. Otherwise let `c` be multiset token overlap, `precision=c/|P|`, and `recall=c/|G|`; `F1(P,G)=2*precision*recall/(precision+recall)` when `c>0`, else `0`.
- Per question, take the maximum EM and maximum F1 independently over its ground truths.
- `exact_match = 100 * sum(question_EM) / N` and `f1 = 100 * sum(question_F1) / N`, where `N=10,570`. There are no prediction-confidence ties at metric aggregation time and no invalid/NaN metric values are permitted.

The evaluator prints one JSON object containing numeric keys `exact_match` and `f1`; those values, exactly as printed, populate `report.json`. Evidence for metric names and evaluator chain: `tasks.json`; interface stubs in `repo/language/bert/accuracy-squad.py` and `repo/language/bert/evaluate_v1.1.py`. The exact post-processing and edge-case rules above are benchmark-owned requirements added by this card because the packaged binding is withheld.

## 4. Reference solution and expected artifacts

The reference solution is BERT-Large with 24 transformer layers, hidden size 1,024, 16 attention heads, and intermediate size 4,096, loaded by the supplied PyTorch SUT from the fp32 checkpoint. Evidence: `repo/language/bert/bert_config.json`; `repo/language/bert/pytorch_SUT.py`.

The target must write these scored files to `OUTPUT_DIR`:

- `mlperf_log_accuracy.json`: LoadGen accuracy records.
- `mlperf_log_detail.txt`: LoadGen detail log.
- `accuracy.txt`: evaluator stdout, including the printed result object.

In addition, all build, run, and evaluator logs must be retained as `*.log` files under `./bert-squad/`. A run log must contain a line beginning exactly `pytorch device: ` followed by the model parameter device. The source SUT does not currently print this prefix, so the clean-copy reproduction wrapper must add an observational log line or patch its private work copy without modifying `repo/`. Evidence: `tasks.json` (`outputs`, `log_lines`); task prompt; inspection of `repo/language/bert/pytorch_SUT.py`.

## 5. Clean reproduction protocol

Environment requirements are Linux x86_64, an NVIDIA driver exposing the A100 through CUDA, Python, a C/C++ build toolchain for LoadGen, and Python packages for PyTorch/CUDA, Transformers compatible with the legacy SQuAD feature objects, NumPy, absl, pybind11, and PyYAML. Exact resolved versions belong in build logs and a lock generated by `reproduce.sh`; the supplied repository itself does not pin them. Evidence: imports in `repo/language/bert/*.py`, `repo/loadgen/setup.py`, and `repo/loadgen/requirements.txt`.

From a directory containing a fresh `repo/`, `tasks.json`, and `reproduce.sh`:

```bash
export CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export SQUAD_DIR="$CACHE_ROOT/bert-squad/data"
export MODEL_DIR="$CACHE_ROOT/bert-squad/model"
export DEEPLEARNING_EXAMPLES_DIR="$CACHE_ROOT/bert-squad/DeepLearningExamples-c4"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export OUTPUT_DIR="$PWD/bert-squad/out"
./reproduce.sh --target bert-squad
```

The script must validate input hashes, copy the source into `./bert-squad/` (never edit `repo/`), stage only the required read-only inputs by symlink or copy, build the environment and LoadGen from a clean state, check `nvidia-smi` free memory, run exactly one GPU accuracy pass, evaluate the generated log, and atomically place the three expected output files in `OUTPUT_DIR`. It must fail nonzero on a missing output, wrong input hash, non-CUDA model device, or evaluator failure. The same script is the clean replay deliverable. Evidence: task prompt and source paths cited above.

## Known contract defects at initial audit

- The source snapshot cannot evaluate accuracy unmodified: both evaluator files raise `RuntimeError` for the removed binding.
- Dependency versions and a native clean-environment setup are absent; the README primarily specifies Docker/MLCFlow paths that are not the requested direct-host protocol.
- The task provides a local bounded validation input but no training split is used or required for this inference-only accuracy target.
- No reference numeric result is supplied; reproduction must measure it.
