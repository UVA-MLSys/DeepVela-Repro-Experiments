# BERT-Large fp32 SQuAD v1.1 Accuracy

This benchmark measures extractive question-answering accuracy for the supplied BERT-Large
fp32 checkpoint on the fixed SQuAD v1.1 validation set. It exists to reproduce the accuracy
path of the repository snapshot identified in `tasks.json`, including MLPerf LoadGen logging
and the repository-owned SQuAD evaluator.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motifs:** none assigned; this contract measures accuracy, not a systems-performance
quantity.

## 1. Problem specification and constraints

**Task.** Given a natural-language question and a Wikipedia passage encoded as BERT WordPiece
tokens, predict the contiguous passage span that answers the question. The task runs the
PyTorch backend in LoadGen's Offline AccuracyOnly mode. The requested entry point is
`python3 run.py --backend=pytorch --accuracy`; Offline is the default scenario
(`tasks.json`; `repo/language/bert/run.py`, `get_args` and `main`).

**Inputs.** The bounded input is the read-only file
`$SQUAD_DIR/dev-v1.1.json`. `repo/language/bert/squad_QSL.py` tokenizes it with
`$MODEL_DIR/vocab.txt` using uncased BERT WordPiece tokenization, maximum sequence length 384,
maximum question length 64, and document stride 128. Each model input comprises `input_ids`,
`input_mask`, and `segment_ids`; each is presented to the network as one integer tensor with a
batch dimension (`repo/language/bert/pytorch_SUT.py`, `process_sample`).

**Outputs.** The model emits one start logit and one end logit per input token, represented in
the LoadGen accuracy log as float32 bytes with shape `[sequence_length, 2]`. Post-processing
selects an answer span of at most 30 tokens from the 20 best start/end candidates and maps it
back to source text (`repo/language/bert/accuracy-squad.py`, `load_loadgen_log` and
`write_predictions`). The target must write these files to `OUTPUT_DIR` (`tasks.json`):

- `mlperf_log_accuracy.json`: LoadGen accuracy records;
- `mlperf_log_detail.txt`: LoadGen detail log;
- `accuracy.txt`: evaluator standard output, including the final JSON object with
  `exact_match` and `f1`.

All build, run, and evaluator logs are also retained as `*.log` in the target work directory.
The run log must contain a line beginning `pytorch device: ` (`tasks.json`).

**System constraints.** The run is direct on this machine's shared NVIDIA A100 80 GB GPU, not
through Slurm. Free GPU memory must be checked immediately before each GPU run, GPU runs must be
serialized, and only processes started by this reproduction may be changed or stopped. Inputs
are read-only. Package resolution must set
`UV_CACHE_DIR=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv` and
`UV_EXCLUDE_NEWER=2026-11-10`. Work and persistent intermediates must remain under this
workspace. The repository input is the source tree of commit
`3fbc329939999c13d0a7b5e67fb2092287e06047` without Git metadata; the separately staged
DeepLearningExamples input is commit `729963dd47e7c8bd462ad10bfac7a7b0b604e6dd`
(user-supplied task contract).

## 2. Dataset

**Summary and split.** `$SQUAD_DIR/dev-v1.1.json` identifies itself as version 1.1 and contains
48 articles, 2,067 paragraphs, and 10,570 questions with 10,570 distinct question IDs
(direct inspection of the supplied file). It is the sole supplied split and is used only for
validation/evaluation. No training or test split is supplied, so this package does not define a
complete canonical train/validation/test partition.

| Split | Size | Purpose |
|---|---:|---|
| Validation | 10,570 questions | Model inference and accuracy evaluation |
| Train | not supplied | Outside this reproduction |
| Test | not supplied | Outside this reproduction |

**JSON schema.** The root has `version` (string, `"1.1"`) and `data` (article array). Each
article has `title` (string) and `paragraphs` (array). Each paragraph has `context` (source
string) and `qas` (array). Each question record has `id` (unique string), `question` (string),
and `answers` (one or more acceptable answers). Each answer has `text` (answer string) and
`answer_start` (zero-based character offset in `context`) (direct inspection of
`$SQUAD_DIR/dev-v1.1.json`; consumed by `repo/language/bert/create_squad_data.py`).

**Access, provenance, and versioning.** This reproduction uses only the staged, read-only path
named above. `repo/language/bert/README.md` identifies the source as SQuAD v1.1 and the model
table points to versioned model artifacts; the repository README and Makefile document acquisition
workflows. The staged file itself does not include a license or persistent source URI, so open
access and licensing are not established by the supplied artifacts.

**FAIR status.** Question IDs and the schema make instances findable, and JSON plus the SQuAD
record structure are interoperable. Reuse is supported for this exact staged version by the
checked-in preprocessing (`create_squad_data.py`, `squad_QSL.py`) and fixed tokenizer parameters.
Persistent open access is not evidenced in the staged dataset itself. A complete canonical split
set is not supplied.

**Boundedness.** The validation JSON, vocabulary, and checkpoint are immutable inputs. No
augmentation, enrichment, fine-tuning, question filtering, or `--max_examples` restriction is
permitted for the reported result (user-supplied task contract; `tasks.json`).

## 3. Performance metrics

Both metrics are percentages over all 10,570 validation questions and are computed by
`repo/language/bert/evaluate_v1.1.py` after `accuracy-squad.py` converts LoadGen logits to answer
strings.

Let `N(s)` lowercase `s`, delete ASCII punctuation, delete the articles `a`, `an`, and `the`,
and collapse whitespace. For question `i`, prediction `p_i`, and acceptable references `G_i`:

- **Exact match:** `100 / n * sum_i max_{g in G_i} 1[N(p_i) = N(g)]`.
- **F1:** tokenize `N(p_i)` and `N(g)` on whitespace. Let `c` be the size of their multiset
  token intersection, `P=c/|p|`, and `R=c/|g|`; reference F1 is `2PR/(P+R)`. If `c=0`, F1 is
  zero. The per-question score is the maximum over acceptable references, and the reported F1
  is 100 times the mean per-question score.

An unanswered question remains in the denominator and scores zero. Exact match treats two empty
normalized strings as equal; F1 returns zero when their overlap is empty. Multiple references are
resolved by the maximum score (a metric tie therefore has no special effect). Invalid JSON,
missing required schema fields, an empty reference list, or an empty dataset is not assigned a
score by the evaluator and is a failed evaluation. NaN/Inf model outputs are not given special
handling and therefore invalidate a trustworthy result. Higher is better for both metrics; no
aggregate across exact match and F1 is defined (`repo/language/bert/evaluate_v1.1.py`).

## 4. Reference solution

**Model and code.** The reference is BERT-Large for extractive question answering, using the
repository's PyTorch SUT and the staged `model.pytorch` checkpoint. The configuration is 24
Transformer layers, hidden size 1024, intermediate size 4096, 16 attention heads, vocabulary
30,522, maximum position embeddings 512, GELU activations, and 0.1 attention/hidden dropout
(`repo/language/bert/bert_config.json`). In evaluation the model is put in `eval()` mode and
run under `torch.no_grad()` on CUDA when available (`repo/language/bert/pytorch_SUT.py`). The
README identifies the checkpoint as BERT-Large trained with NVIDIA DeepLearningExamples and
converted to PyTorch; the training/conversion sources are included or separately staged
(`repo/language/bert/README.md`; `repo/language/bert/bert_tf_to_pytorch.py`).

**Reference results.** `repo/language/bert/README.md` reports F1 `90.874%` for the fp32 PyTorch
model. The measured full run and independent clean-copy replay both printed exact match
`83.68968779564806` and F1 `90.87487229720105`. These authoritative reproduced values are the
final JSON in `accuracy.txt` and are copied exactly into `report.json`.

**Requirements.** NVIDIA A100 80 GB GPU and driver, Python with a CUDA-enabled PyTorch,
Transformers compatible with the checkpoint and legacy preprocessing, NumPy, absl-py, six,
setuptools/pkg_resources, and a Python build of the checked-in LoadGen are required. The staged
DeepLearningExamples tree must appear as `language/bert/DeepLearningExamples`. The historical
container pins torch 1.4.0, transformers 2.4.0, NumPy 1.18.0, and related packages, but those
versions do not support the current Python; `reproduce.sh` must create a compatible explicit
environment while preserving evaluator semantics (`repo/language/bert/Dockerfile`).

## 5. Reproducible protocol

From a clean copy of the repository placed beside `reproduce.sh`, with the user-supplied inputs
at their fixed absolute paths:

1. Set `OUTPUT_DIR` to an existing or creatable output directory.
2. Run `./reproduce.sh --target bert-squad` from the common parent directory.
3. The script creates `./bert-squad`, stages a writable repository copy and symlinks/copies the
   read-only model, data, vocabulary, and DeepLearningExamples inputs without modifying them.
4. It creates its Python environment using only the shared uv cache, builds the checked-in
   LoadGen, preprocesses all 10,570 questions, checks `nvidia-smi` free memory, and runs exactly
   `python3 run.py --backend=pytorch --accuracy` with Offline left as the default.
5. It runs `accuracy-squad.py` on the generated accuracy log, preserves every phase log under
   `./bert-squad`, and copies the three declared output files to `OUTPUT_DIR`.
6. Accept the run only if all three files are nonempty, the detail log reports a valid AccuracyOnly
   run, the run log contains `pytorch device: cuda:0` (or another explicit CUDA device), and the
   evaluator's final line parses as JSON containing finite `exact_match` and `f1` values.

The executable `reproduce.sh` is the clean-environment protocol owned by this benchmark package.
`report.json` records values exactly as printed, with shape
`{"bert-squad":{"exact_match":<value>,"f1":<value>}}` (`tasks.json`).

**Motivation and background.** Extractive question answering tests whether a language model can
locate an answer span in supplied evidence. This accuracy reproduction provides a fixed semantic
check for the BERT SUT and its LoadGen byte-output/post-processing path before systems-performance
comparisons. It serves ML practitioners validating model fidelity and systems researchers
validating an inference harness (`repo/language/bert/README.md`).

**Citation.** The supplied artifacts do not provide a benchmark-paper citation. Cite the source
snapshot commit, SQuAD v1.1, BERT-Large checkpoint artifact identified in
`repo/language/bert/README.md`, and this benchmark card. No claim of MLCommons Science endorsement
is made here.
