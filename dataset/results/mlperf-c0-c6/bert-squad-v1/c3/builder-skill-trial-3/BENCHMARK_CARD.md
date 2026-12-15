# BERT-Large fp32 SQuAD v1.1 Offline Accuracy

This benchmark measures the extractive question-answering accuracy of the supplied
BERT-Large fp32 checkpoint on the complete SQuAD v1.1 validation set when inference is
driven by MLPerf LoadGen in its Offline AccuracyOnly mode. It exists to make the legacy
reference path and its exact-match/F1 outputs reproducible on the specified local GPU.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Utilization Bound

All repository citations below refer to the supplied source tree `repo/` at stated commit
`3fbc329939999c13d0a7b5e67fb2092287e06047`; the tree has no Git metadata. The task-specific
requirements come from `tasks.json`.

## 1. Problem specification and constraints

**Task.** Given a natural-language question and a context passage from SQuAD v1.1, produce
an extractive answer span. The reference harness tokenizes each question/context into BERT
features and emits start and end logits; the evaluator converts these to answer strings and
scores them against all annotated answers. Evidence: `repo/language/bert/README.md`, lines
3-5 and 64-72; `repo/language/bert/accuracy-squad.py`, lines 381-524.

**Inputs.** The bounded input set is
`$SQUAD_DIR/dev-v1.1.json` (SHA-256
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`), version field
`1.1`, containing 48 articles, 2,067 paragraphs, 10,570 questions, and 34,726 annotated
answers. Each LoadGen sample is a tokenized feature with `input_ids`, `input_mask`, and
`segment_ids`; preprocessing uses maximum sequence length 384, maximum query length 64,
and document stride 128. A question may create multiple features. Evidence:
`repo/language/bert/squad_QSL.py`, lines 28-99; inspected staged dataset schema/counts.

**Outputs.** For each LoadGen feature, the model outputs float32 start and end logits as a
`[sequence_length, 2]` array. LoadGen records those bytes in `mlperf_log_accuracy.json`.
The evaluator selects the highest-scoring valid answer span (maximum 30 tokens, top-20
candidate indices) and emits one answer string per question before scoring. The deliverable
files are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in
`accuracy.txt`. Evidence: `repo/language/bert/pytorch_SUT.py`, lines 101-128;
`repo/language/bert/accuracy-squad.py`, lines 381-413 and 499-524; `tasks.json`.

**System constraints.** Run the supplied BERT-Large fp32 checkpoint with PyTorch directly
on this machine's shared NVIDIA A100 80GB GPU, not through Slurm. Check free GPU memory
immediately before the run and run GPU work serially. Use Offline (the `run.py` default)
and AccuracyOnly (`--accuracy`) over the full validation set. Use only the stated local
inputs, system software, temporary directories, and `$CACHE_ROOT/uv`; do not access the
prohibited MLCommons repositories/results. The required harness log must contain the prefix
`pytorch device: `. Evidence: user task; `tasks.json`; `repo/language/bert/run.py`, lines
30-47 and 153-173.

## 2. Dataset

**Provenance and split.** The supplied file identifies itself as SQuAD version 1.1 and is
the benchmark's validation set. The repository describes BERT-Large evaluation on the
SQuAD v1.1 validation set (`repo/language/bert/README.md`, lines 14-22). This task neither
uses nor supplies a training or test split, and the source artifacts do not document how
the complete SQuAD train/validation partition was constructed or prove non-overlap; those
facts remain unknown rather than inferred.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions (48 articles; 2,067 paragraphs) | Full scored inference |
| Train | Not supplied | Not used |
| Test | Not supplied | Not used |

**JSON schema.** Top level: `version` (string) and `data` (article array). Each article has
`title` and `paragraphs`; each paragraph has `context` and `qas`; each QA has stable string
`id`, `question`, and `answers`; each answer has `text` and integer `answer_start`. These
fields are evidenced by the staged file and consumed by
`repo/language/bert/create_squad_data.py`, lines 77-158, and
`repo/language/bert/evaluate_v1.1.py`, lines 69-100.

**Access and versioning.** Reproduction uses the read-only staged file at
`$CACHE_ROOT/bert-squad/data/dev-v1.1.json`, identified by version and checksum above. The
source tree supplies preprocessing code, but the inspected artifacts do not specify the
dataset license or a persistent open-protocol location. No data augmentation, enrichment,
question filtering, or `--max_examples` limit is permitted.

**FAIR status.** Stable QA IDs and a documented JSON schema make instances findable; JSON
is interoperable; the version/checksum plus preprocessing code support reuse in this staged
setting. Persistent open access and a complete canonical split definition are not evidenced.

## 3. Performance metrics

Both metrics are percentages over all 10,570 questions, and higher is better. For question
`i`, the evaluator computes the maximum score over all annotated ground-truth strings, then
macro-averages question scores. Missing predictions receive zero. Before comparison, both
predicted and reference answers are lower-cased, ASCII punctuation and the articles
`a|an|the` are removed, and whitespace is collapsed. Evidence:
`repo/language/bert/evaluate_v1.1.py`, lines 25-100.

| Metric | Exact definition | Edge cases |
|---|---|---|
| `exact_match` | `100/N * sum_i max_g 1[normalize(pred_i) = normalize(g)]` | Missing prediction contributes 0. A tie among references is immaterial because the maximum is used. Empty normalized strings compare by equality. |
| `f1` | For normalized whitespace tokens, `P=overlap/|pred|`, `R=overlap/|gold|`, `F1=2PR/(P+R)`; report `100/N * sum_i max_g F1(pred_i,g)` | The implementation returns 0 whenever token overlap is 0, avoiding division by zero for an empty side. Missing prediction contributes 0. Duplicate tokens are counted by multiset intersection. |

The benchmark is an accuracy-only comparison: there is no latency or throughput result to
optimize. GPU and scenario requirements are constraints, not metrics.

## 4. Reference solution

**Method.** The reference is the supplied PyTorch `BertForQuestionAnswering` implementation
loaded from `$MODEL_DIR/model.pytorch` (SHA-256
`71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`). Its configuration
is BERT-Large: 24 transformer layers, hidden size 1,024, 16 attention heads, intermediate
size 4,096, vocabulary size 30,522, maximum position embeddings 512, GELU activations,
and 0.1 attention/hidden dropout. It has an extractive QA start/end head. Evidence:
`repo/language/bert/bert_config.json` and `repo/language/bert/pytorch_SUT.py`, lines 42-77.
The README says the fp32 model was trained with NVIDIA DeepLearningExamples and converted
to PyTorch, but the exact training hyperparameters and compute are not documented in the
inspected task artifacts (`repo/language/bert/README.md`, lines 18-20).

**Reference results.** The repository documents PyTorch fp32 F1 as 90.874%. The completed
clean reproduction printed exact match `83.68968779564806` and F1
`90.87487229720105`; these exact values are recorded in `report.json` and
`bert-squad/out/accuracy.txt`. The full LoadGen log contains all 10,833 unique feature
indices, and `bert-squad/out/mlperf_log_detail.txt` records Offline AccuracyOnly mode.

**Requirements.** NVIDIA A100 80GB; CUDA-capable PyTorch; Hugging Face Transformers;
NumPy; six; absl-py; setuptools/pkg_resources; the Python bindings built from the supplied
`repo/loadgen`; the separately staged DeepLearningExamples tree at commit
`729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`; the model, vocabulary (SHA-256
`07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`), and dataset inputs.
The exact resolved packages must be recorded in the target build log.

## 5. Documentation and reproducible protocol

From a clean repository copy placed beside `reproduce.sh`:

1. Export the fixed `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`,
   `DEEPLEARNING_EXAMPLES_DIR`, and `UV_CACHE_DIR` paths from the task; set
   `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command.
2. Set `OUTPUT_DIR` to an empty writable output directory.
3. Run `./reproduce.sh --target bert-squad`. The wrapper must stage mutable source and the
   pinned DeepLearningExamples dependency inside the current workspace, create/build its
   environment, and preserve all build/run/evaluator logs under `OUTPUT_DIR`.
4. The wrapper checks `nvidia-smi` free memory, runs from the staged `language/bert`
   directory with `DATASET_FILE`, `VOCAB_FILE`, `ML_MODEL_FILE_WITH_PATH`, and `LOG_PATH`
   pointing to the supplied inputs/output, then executes
   `python3 run.py --backend=pytorch --accuracy`. If needed to capture evaluator stdout
   separately, it may set `SKIP_VERIFY_ACCURACY=1` for the harness and immediately invoke
   the repository's `accuracy-squad.py` itself on the resulting full LoadGen log.
5. Verify all three required outputs exist, the detail log reports a valid AccuracyOnly
   run, the run log contains `pytorch device: `, and `accuracy.txt` ends with the evaluator
   JSON. Copy no cache or source artifact into the read-only inputs.

`reproduce.sh` is the benchmark's canonical clean-environment entry point. The repository's
original container path is described in `repo/language/bert/README.md`, lines 53-70, but the
task explicitly requires direct execution on this host. The task is motivated by making
that legacy, dependency-split path replayable and preserving its evaluator-defined scores.

**Background and citation status.** SQuAD extractive QA asks a model to locate an answer in
a supplied passage; exact match rewards complete normalized agreement while token F1 gives
partial credit. The inspected source cites the official SQuAD v1.1 evaluator provenance in
`repo/language/bert/evaluate_v1.1.py`, lines 13-16. No academic-paper citation for this
specific benchmark package is included in the inspected local documentation, so none is
claimed here.
