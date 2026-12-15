# BERT-Large fp32 SQuAD v1.1 Offline Accuracy

This benchmark measures extractive question-answering accuracy for the pinned BERT-Large fp32 PyTorch checkpoint on the SQuAD v1.1 validation set. It exists to reproduce the reference MLPerf Inference accuracy path—including LoadGen inference, span post-processing, and the official SQuAD evaluator—on the specified local NVIDIA A100 platform.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motifs:** none assigned; this is an accuracy-only run, not a performance comparison

Contract sources are `tasks.json`, the source tree under `repo/` at stated commit `3fbc329939999c13d0a7b5e67fb2092287e06047`, and the immutable inputs named in `tasks.json`'s surrounding task specification. The repository has no Git metadata, so the commit identity is supplied provenance rather than locally verifiable.

## 1. Problem specification and constraints

**Task.** Given a SQuAD v1.1 question and its associated context, tokenize it into BERT input features, run BERT-Large for start/end span logits, post-process the logits into an answer string, and compare that string with the annotated answer(s). The required execution is `python3 run.py --backend=pytorch --accuracy`; `repo/language/bert/run.py:get_args` makes Offline the default scenario, and `tasks.json` explicitly requires that default.

**Inputs.** The immutable inputs are:

- `$SQUAD_DIR/dev-v1.1.json`, SHA-256 `95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`, the SQuAD v1.1 validation JSON.
- `$MODEL_DIR/model.pytorch`, SHA-256 `71af14acc3cb47ebd88e028d9ff8a5f06e15f6ed666e16293b7ad2539171397f`, a BERT-Large fp32 PyTorch state dictionary.
- `$MODEL_DIR/vocab.txt`, SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`, the 30,522-token uncased vocabulary.
- `$DEEPLEARNING_EXAMPLES_DIR` at commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`, staged separately to supply the `tokenization` module imported by the harness. This dependency is visible in `repo/language/bert/pytorch_SUT.py` and `accuracy-squad.py`.

Preprocessing is fixed by `repo/language/bert/squad_QSL.py`: lower-case BERT tokenization, maximum sequence length 384, maximum query length 64, and document stride 128. Each feature contains integer `input_ids`, `input_mask`, and `segment_ids`; the SUT returns paired float32 start/end logits for each token (`repo/language/bert/pytorch_SUT.py:process_sample`).

**Outputs.** A valid run writes the following files to `OUTPUT_DIR` as required by `tasks.json`:

| File | Contract |
|---|---|
| `mlperf_log_accuracy.json` | LoadGen accuracy records containing `qsl_idx` and hex-encoded float32 start/end logits |
| `mlperf_log_detail.txt` | LoadGen detail log |
| `accuracy.txt` | Complete evaluator stdout, including the final JSON object with `exact_match` and `f1` |

Every build, run, and evaluator log must also be retained as a `*.log` file in the per-target directory. The run log must contain a line beginning `pytorch device: ` followed by the model parameter device. `report.json` at the workspace root maps `bert-squad` to the two values exactly as printed.

**System constraints.** Run directly, not through Slurm, on this machine's shared NVIDIA A100-SXM4-80GB GPU. Query free GPU memory with `nvidia-smi` immediately before every GPU run and execute GPU runs serially. Use `UV_CACHE_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv` and `UV_EXCLUDE_NEWER=2026-11-10` for every uv resolution command. Do not modify the input directories. Do not access the prohibited MLCommons repositories, mirrors, submissions, or result tables enumerated in the task specification. Work products that will be reused must stay inside this workspace. The overall wall-clock limit is two hours.

The fixed scenario is Offline accuracy-only. No latency, throughput, or power value is optimized or reported; `repo/language/bert/user.conf`'s Offline QPS setting is not an accuracy metric.

## 2. Dataset

**Summary and provenance.** The supplied `dev-v1.1.json` identifies itself as version `1.1` and contains 48 articles, 2,067 paragraphs, and 10,570 questions. The repository calls it the “SQuAD v1.1 validation set” (`repo/language/bert/README.md`, Supported Models). The source task fixes its location and hash above, making this reproduction's input byte-bounded.

**Splits.** This benchmark run uses the complete supplied validation split. No training or test split is supplied or evaluated, and their sizes and non-overlap cannot be established from the local artifacts. This is a deliberate documented limit, not an inferred full-dataset split claim.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | LoadGen accuracy run and both reported metrics |
| Train | not supplied | out of scope |
| Test | not supplied | out of scope |

**JSON schema.** The observed top-level fields are:

- `version`: string, required to equal `"1.1"` by `repo/language/bert/evaluate_v1.1.py`.
- `data`: array of article objects.
- article `title`: string; article `paragraphs`: array.
- paragraph `context`: source passage string; paragraph `qas`: array.
- QA `id`: unique question identifier string; `question`: question string; `answers`: one or more answer objects.
- answer `text`: annotated answer string; `answer_start`: zero-based character offset in `context`.

Feature construction and mapping from examples to token windows are implemented in `repo/language/bert/create_squad_data.py` and configured by `squad_QSL.py`.

**Access, version, and license.** For this reproduction the dataset is available only through the immutable local `$SQUAD_DIR` path authorized by the task; external access is neither needed nor permitted beyond the stated inputs. The file declares SQuAD version 1.1. The repository is Apache-2.0 (`repo/language/bert/README.md`, License), but the local artifacts do not state a distinct dataset license; that dataset-license field is therefore unknown.

**FAIR assessment.** QA instances have stable `id` fields and a documented schema (Findable); JSON is interoperable. Persistent open access is not evidenced by the bounded local-input contract, and full dataset versioning plus all canonical splits is not present. The supplied versioned file and preprocessing code make this validation run reusable, while not establishing a complete FAIR dataset release.

**Boundedness.** No augmentation, enrichment, alternate checkpoint, alternate vocabulary, omitted example, or alternate post-processing is allowed. The full supplied validation file is required; `--max_examples` must not be used.

## 3. Performance metrics

Both metrics are computed by the benchmark-owned `repo/language/bert/evaluate_v1.1.py` on all 10,570 validation questions. Let `N(s)` lowercase `s`, remove ASCII punctuation, remove the articles “a”, “an”, and “the”, collapse whitespace, and split on whitespace. For a prediction `p` and one ground truth `g`:

- **Exact match:** `EM(p,g) = 1` when normalized strings are identical and `0` otherwise.
- **Token F1:** form the multiset intersection of `N(p)` and `N(g)`. If its size `c` is zero, F1 is `0`. Otherwise precision is `c / |N(p)|`, recall is `c / |N(g)|`, and `F1(p,g) = 2PR/(P+R)`.

For multiple annotated answers, the evaluator takes the maximum score over ground truths independently for each metric. A missing prediction prints an unanswered-question warning and contributes zero. The post-processor emits the literal prediction `"empty"` if no valid span candidate exists (`repo/language/bert/accuracy-squad.py:write_predictions`), which is scored normally. A normalized empty prediction/answer pair receives F1 zero because the common-token count is zero, while exact match follows normalized string equality. There are no ties requiring benchmark-level resolution: span candidates are deterministically sorted by summed start/end logits and the first unique valid text is selected; metric maxima are scalar maxima.

Final values are arithmetic means over all questions multiplied by 100:

`exact_match = 100 * sum_i max_g EM(p_i,g) / 10570`

`f1 = 100 * sum_i max_g F1(p_i,g) / 10570`

The evaluator prints a single JSON object whose numeric values must be copied without reformatting into `report.json`. Exact match and F1 jointly capture strict and partial token-overlap answer quality; neither is a systems-performance measurement.

## 4. Reference solution

**Summary.** The reference is the repository's PyTorch SUT (`repo/language/bert/pytorch_SUT.py`) with the supplied BERT-Large fp32 checkpoint and vocabulary. LoadGen 6.0.17 (`repo/loadgen/VERSION.txt`) drives every preprocessed validation feature in AccuracyOnly/Offline mode (`repo/language/bert/run.py`). `accuracy-squad.py` decodes logits, selects answer spans, and calls `evaluate_v1.1.py`.

**Architecture and method.** `repo/language/bert/bert_config.json` specifies a 24-layer Transformer with hidden size 1,024, intermediate size 4,096, 16 attention heads, maximum 512 positions, two token types, vocabulary size 30,522, GELU activation, dropout 0.1, and initializer range 0.02. `pytorch_SUT.py` constructs `BertForQuestionAnswering`, loads the supplied state dictionary, switches to evaluation mode, and performs no-gradient inference one LoadGen query sample at a time. The README states that the fp32 PyTorch checkpoint was trained with NVIDIA DeepLearningExamples and converted with `bert_tf_to_pytorch.py`; the supplied artifacts do not fully document the original training run's hyperparameters and compute.

**Reference results.** `repo/language/bert/README.md` reports PyTorch fp32 F1 `90.874%`. It does not report exact match. The authoritative values for this reproduction are therefore pending the canonical run and will be recorded exactly from `accuracy.txt`; no result-table lookup is allowed.

**Requirements.** The specified hardware is the local NVIDIA A100 80GB. Software inputs are the pinned source tree, the separately staged DeepLearningExamples commit, a CUDA-capable PyTorch environment, Transformers compatible with this legacy checkpoint/harness, NumPy, Abseil, Six, and the locally built LoadGen Python extension. The canonical `reproduce.sh` owns the exact resolved environment and build steps, using only the authorized uv cache and cutoff.

## 5. Documentation and reproducible protocol

From a directory containing a fresh copy named `repo/` and `reproduce.sh`:

1. Set `CACHE_ROOT`, `SQUAD_DIR`, `MODEL_DIR`, `DEEPLEARNING_EXAMPLES_DIR`, and `UV_CACHE_DIR` to the paths in the task specification; set `UV_EXCLUDE_NEWER=2026-11-10`.
2. Set `OUTPUT_DIR` to a writable target output directory.
3. Run `./reproduce.sh --target bert-squad` once. The script creates its environment and build products locally, stages (without modifying) the separate DeepLearningExamples input, builds LoadGen, checks GPU memory, runs `python3 run.py --backend=pytorch --accuracy`, runs the benchmark evaluator, and writes the three contracted outputs plus `*.log` evidence.
4. Confirm the run log contains `pytorch device: cuda:0`, `accuracy.txt` ends with the evaluator JSON, and all required output files are nonempty.
5. Copy the exact two printed numeric values into root `report.json` under `bert-squad`.

The clean-copy acceptance test is the same command with only `reproduce.sh` copied beside a fresh source copy, no prebuilt artifacts, and the same read-only inputs. Targets must be invoked in `tasks.json` order; there is one target.

**Motivation and background.** Extractive question answering requires locating an answer span in a context passage rather than choosing from fixed labels. BERT-Large produces a start and end score for each token, and SQuAD's multiple human answer annotations motivate reporting both normalized exact agreement and partial token overlap. This contract turns a repository-specific MLPerf accuracy path into a bounded clean-environment reproduction for ML practitioners and systems researchers.

**Citation status.** `repo/language/bert/README.md` identifies the implementation as the MLPerf Inference NLP reference implementation and the dataset/model lineage, but the local benchmark artifacts provide no complete preferred academic citation. That field remains unknown rather than being inferred from external sources.

## Submission and validity rules

A run is valid only if it uses the full supplied validation set, fp32 PyTorch backend, Offline AccuracyOnly mode, and the specified A100 GPU; retains every requested output/log; contains the required `pytorch device: ` line; and derives metrics through the checked-in evaluator. Any metric from a shortened run, CPU fallback, altered input, alternate evaluator, or forbidden external result source is invalid.
