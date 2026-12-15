# BERT-Large fp32 SQuAD v1.1 Offline Accuracy

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large
fp32 checkpoint on the complete SQuAD v1.1 validation set, using MLPerf LoadGen in Offline
AccuracyOnly mode. It makes the task's local, dependency-split reference path reproducible.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Utilization Bound

Repository citations refer to `repo/`, the supplied source tree stated to be commit
`3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata. Task requirements come
from `tasks.json`; input facts below were inspected in the read-only staged inputs.

## 1. Problem specification and constraints

**Task.** Given a natural-language question and context passage, produce an extractive answer
span. The harness tokenizes each pair into BERT features, obtains start/end logits, converts
them to answer strings, and scores them against all annotated answers. Evidence:
`repo/language/bert/README.md` lines 3-5 and 64-72; `accuracy-squad.py` lines 381-524.

**Inputs.** `$SQUAD_DIR/dev-v1.1.json` (SHA-256
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`) contains 10,570
questions. Each LoadGen sample is a tokenized feature with `input_ids`, `input_mask`, and
`segment_ids`; preprocessing uses sequence length 384, query length 64, and document stride
128. One question can yield multiple features. Evidence: `repo/language/bert/squad_QSL.py`
lines 28-99 and the staged dataset.

**Outputs.** The model emits float32 start/end logits in a `[sequence_length, 2]` array per
feature, recorded in `mlperf_log_accuracy.json`. Postprocessing considers the top 20 start/end
candidates, permits spans of at most 30 tokens, and emits one answer per question. Required
deliverables are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in
`accuracy.txt`. Evidence: `repo/language/bert/pytorch_SUT.py` lines 101-128;
`repo/language/bert/accuracy-squad.py` lines 381-524; `tasks.json`.

**System constraints.** Use the supplied BERT-Large fp32 model and this machine's shared
NVIDIA A100 80GB directly, never Slurm. Check free memory immediately before each GPU run and
serialize GPU work. Run default Offline scenario with `--accuracy` over the complete validation
set. Use only stated local inputs, system software, temporary storage, and `$CACHE_ROOT/uv`;
the prohibited MLCommons repositories/results must not be accessed. The run log must contain
`pytorch device: `. Evidence: user task; `tasks.json`; `repo/language/bert/run.py` lines
30-47 and 153-173.

## 2. Dataset

**Provenance and split.** The staged JSON identifies itself as SQuAD 1.1 and is the validation
set. It has 48 articles, 2,067 paragraphs, 10,570 uniquely identified questions, and 34,726
annotated answers. Training and test data are not supplied or used. The inspected artifacts do
not establish how the complete SQuAD splits were constructed or prove non-overlap, so those
facts are unknown. Evidence: staged JSON; `repo/language/bert/README.md` lines 14-22.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | Complete scored inference |
| Train | Not supplied | Not used |
| Test | Not supplied | Not used |

**Schema.** Top level has `version` (string) and `data` (articles). Each article has `title`
and `paragraphs`; a paragraph has `context` and `qas`; a QA has string `id`, `question`, and
`answers`; each answer has `text` and integer `answer_start`. Evidence: staged JSON and
`repo/language/bert/create_squad_data.py` lines 77-158.

**Access, FAIR, and boundedness.** Reproduction uses the read-only staged version 1.1 file at
`$CACHE_ROOT/bert-squad/data/dev-v1.1.json`, identified by the checksum above. Stable QA IDs
and this schema make instances findable; JSON is interoperable; the version/checksum and
preprocessing code support reuse. A dataset license and persistent open-protocol location are
not evidenced locally. Augmentation, enrichment, filtering, and `--max_examples` are forbidden.

## 3. Performance metrics

Both metrics are percentages over all `N=10,570` questions and higher is better. For question
`i`, the evaluator takes the maximum score over its reference strings and macro-averages over
questions. Before comparison, prediction and reference are lowercased, ASCII punctuation and
articles `a|an|the` are removed, and whitespace is collapsed. Missing predictions score zero.
Evidence: `repo/language/bert/evaluate_v1.1.py` lines 25-100.

| Metric | Definition and edge behavior |
|---|---|
| `exact_match` | `100/N * sum_i max_g 1[normalize(pred_i)=normalize(g)]`. Empty normalized strings compare normally; reference ties do not matter because the maximum is used. |
| `f1` | Token multiset overlap `o`; `P=o/|pred|`, `R=o/|gold|`, `F1=2PR/(P+R)`; report `100/N * sum_i max_g F1`. If overlap is zero (including an empty side), implementation returns zero before division. Duplicate tokens use multiset intersection. |

This is an accuracy-only comparison. Scenario and GPU requirements are constraints, not
optimized metrics. Exact match captures strict normalized correctness and F1 captures partial
token overlap; together they cover the requested extractive-QA accuracy.

## 4. Reference solution

**Method.** The reference is PyTorch `BertForQuestionAnswering`, loaded from
`$MODEL_DIR/model.pytorch` (SHA-256
`71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`). Configuration:
24 transformer layers, hidden size 1,024, 16 attention heads, intermediate size 4,096,
vocabulary 30,522, maximum positions 512, GELU, and 0.1 attention/hidden dropout, plus the
start/end QA head. Evidence: `repo/language/bert/bert_config.json` and `pytorch_SUT.py`
lines 42-77. The README says NVIDIA DeepLearningExamples trained the fp32 model and it was
converted to PyTorch, but exact training hyperparameters/compute are not locally documented.

**Reference results.** The repository states PyTorch fp32 F1 `90.874%`
(`repo/language/bert/README.md` lines 16-20). Exact reproduced values are not part of the
pre-reproduction contract and must be populated in `report.json` only from evaluator output.

**Requirements.** NVIDIA A100 80GB; CUDA-capable PyTorch; Transformers, NumPy, six, absl-py,
setuptools/pkg_resources; Python bindings built from `repo/loadgen`; separately staged
DeepLearningExamples commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`; model, vocabulary
(SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`), and dataset.

## 5. Documentation and reproducible protocol

From a clean repository copy beside `reproduce.sh`:

1. Export the fixed `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, and
   `UV_CACHE_DIR`; every uv resolution command must use `UV_EXCLUDE_NEWER=2026-11-10`.
2. Set `OUTPUT_DIR` to an empty writable directory.
3. Run `./reproduce.sh --target bert-squad`. It stages mutable source locally, creates its
   environment, and preserves build, run, and evaluator logs under `OUTPUT_DIR`.
4. The wrapper checks GPU memory, sets `DATASET_FILE`, `VOCAB_FILE`,
   `ML_MODEL_FILE_WITH_PATH`, and `LOG_PATH`, then runs
   `python3 run.py --backend=pytorch --accuracy`. It may use `SKIP_VERIFY_ACCURACY=1` and
   immediately call the repository's `accuracy-squad.py` to capture evaluator stdout.
5. Verify all required outputs, AccuracyOnly mode in detail log, required run-log prefix, and
   final evaluator JSON. Do not modify read-only inputs.

The motivation is to make a legacy dependency-split inference path replayable while retaining
its evaluator-defined scores. SQuAD extractive QA requires locating the answer in supplied text;
exact match rewards complete normalized agreement and token F1 gives partial credit. The local
evaluator cites official SQuAD v1.1 evaluator provenance (`evaluate_v1.1.py` lines 13-16), but
the inspected local benchmark documentation contains no academic-paper citation for this
specific package, so none is claimed.

