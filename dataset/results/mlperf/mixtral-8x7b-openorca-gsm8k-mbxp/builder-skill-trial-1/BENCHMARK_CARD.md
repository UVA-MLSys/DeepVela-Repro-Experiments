# Mixtral-8x7B OpenOrca, GSM8K, and MBXP Accuracy Benchmark

This benchmark measures greedy Mixtral-8x7B-Instruct-v0.1 generation quality on a fixed
15,000-example validation mixture and records the generated-token count needed to make the
quality result comparable. Its purpose here is a clean, file-based reproduction of the supplied
reference implementation at commit `3fbc329939999c13d0a7b5e67fb2092287e06047` (source supplied
without Git metadata). [Sources: `tasks.json`; `repo/language/mixtral-8x7b/README.md`, opening
summary and “Accuracy Target”.]

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Reasoning & Generalization  
**Computing motif:** Throughput Bound

## 1. Problem specification and constraints

**Task.** Given each record's natural-language prompt as text, use
Mixtral-8x7B-Instruct-v0.1 to greedily generate an answer. Evaluate OpenOrca answers by ROUGE,
GSM8K answers by numeric exact match, and MBXP programs by execution-based pass@1. Run LoadGen
in Offline AccuracyOnly mode over all records. [Sources: `tasks.json`; `SUT.py`, `gen_kwargs` and
`process_queries`; `main.py`, `main`; `evaluate-accuracy.py`, `main`.]

**Inputs.** The sole dataset input is the read-only pandas pickle
`$CACHE_ROOT/mixtral-8x7b/dataset/09292024_mixtral_15k_mintoken2_v1.pkl`. The consumed fields are:

| Field | Meaning and use |
|---|---|
| `input` | prompt text passed through the model tokenizer |
| `tok_input` | pre-tokenized prompt IDs; used by the dataset loader to establish lengths |
| `dataset` | one of `OpenOrca`, `GSM8K`, or `MBXP`; selects postprocessing/evaluation |
| `gt_output` | reference answer or executable tests |
| `id` | MBXP language and entry point, separated at the first underscore |

The exact pandas dtypes and any other columns are not documented by the supplied source.
[Sources: `dataset.py`, `load_processed_dataset`; `evaluate-accuracy.py`, `get_groundtruth`,
`create_mbxp_dict`, and `main`.]

**Outputs.** A valid run writes `mlperf_log_accuracy.json` (one LoadGen record per generated
response, including `qsl_idx` and hex-encoded token bytes), `mlperf_log_detail.txt`, and
`accuracy.txt` containing the evaluator stdout. The six reported scalar results are `rouge1`,
`rouge2`, `rougeL`, `gsm8k`, `mbxp`, and `tokens_per_sample`, copied exactly as printed into
`report.json`. [Sources: `tasks.json`; `evaluate-accuracy.py`, `main`.]

**Fixed constraints.** Use exactly two NVIDIA A100 80 GB GPUs; the README precision is fp16;
the model and dataset are the stated read-only local inputs; generation uses `min_new_tokens=2`,
`max_new_tokens=1024`, `do_sample=False`, and no temperature/top-p sampling; LoadGen scenario is
Offline and mode is AccuracyOnly; evaluate all 15,000 validation records. The complete workflow
must finish within eight wall-clock hours. Package resolution must use only
`UV_CACHE_DIR=$CACHE_ROOT/uv` with `UV_EXCLUDE_NEWER=2026-11-10`. [Sources: user task in
`prompt.md`; `README.md`, “Model” and “Run Accuracy Benchmarks”; `SUT.py`, `gen_kwargs`.]

The source loader does not pass its selected dtype to `from_pretrained`, even though the README
requires fp16. The reproduction wrapper may apply a minimal runtime/source-copy repair to load at
fp16 and use both allocated GPUs; it must not modify `repo` or the read-only inputs. [Sources:
`SUT.py`, `load_model`; `README.md`, “Model”; `tasks.json`, hint.]

## 2. Dataset

**Summary and provenance.** The validation pickle contains 15,000 examples: 5,000 randomly
sampled from each validation split of OpenOrca GPT-4, GSM8K, and MBXP. The random seed, exact
upstream dataset revisions, sampling script, per-record identifiers for non-MBXP records, and
license are unknown in the supplied artifacts. [Source: `README.md`, opening summary.]

| Split | Size | Purpose |
|---|---:|---|
| Train | unknown/not supplied | model training is outside this benchmark |
| Validation | 15,000 (5,000 per component) | the sole accuracy evaluation split |
| Test | unknown/not supplied | not used |

Only the validation mixture is defined; the supplied artifacts do not establish canonical,
non-overlapping train/validation/test splits. The local filename is a version-like identifier,
but no checksum or formal dataset version is given. Access for this reproduction is the fixed
read-only local path in the task. The README also documents an HTTP download, but external access
is forbidden for this run. [Sources: `prompt.md`; `README.md`, “Get Dataset”.]

**FAIR assessment.** Findable: partially (fixed filename but incomplete instance identity);
Accessible: no for this scoped run (local privileged path, and public access was not verified);
Interoperable: pandas pickle is documented but is not a language-neutral community metadata
standard; Reusable: no preprocessing/sampling implementation or exact upstream revisions are
supplied. No augmentation, enrichment, substitution, or post-hoc curation is permitted.
[Sources: `prompt.md`; `README.md`; absence from supplied tree verified during contract audit.]

## 3. Performance metrics

All metrics are computed on the 15,000-record validation mixture by the benchmark-owned supplied
evaluator `repo/language/mixtral-8x7b/evaluate-accuracy.py`.

| Metric | Exact definition | Edge behavior / scope | Direction |
|---|---|---|---|
| `rouge1`, `rouge2`, `rougeL` | For each OpenOrca record, strip text, sentence-tokenize and newline-join prediction/reference, then `evaluate` ROUGE with stemming and without aggregation; report `round(mean(per_sample_score) * 100, 4)` as float. | Empty OpenOrca subset yields no ROUGE keys. Empty strings are passed to the ROUGE implementation. Ties are immaterial. | higher |
| `gsm8k` | `100 * correct / N_GSM8K`. Decode tokens; truncate at `\nQ:`; if “The answer is” occurs, take the first subsequent regex number, otherwise the last regex number; remove commas; float-convert and compare with the float-converted reference using exact equality. | Missing/non-numeric prediction is incorrect. `N_GSM8K=0` would divide by zero. | higher |
| `mbxp` | `100 * passed / N_supported_MBXP`, execution-based pass@1 after language-specific cleanup, with a 20-second checker timeout. Only cpp, python, php, javascript, ruby, and typescript enter the denominator. | Checker exceptions/timeouts fail. `N_supported_MBXP=0` would divide by zero. | higher |
| `tokens_per_sample` | `round(sum(length of every decoded token array) / number of LoadGen log records, 1)`. | Duplicate `qsl_idx` entries do not add metric samples after first occurrence but do remain in `gen_num`; zero records would divide by zero. | comparability constraint, not optimized |

LoadGen token arrays are interpreted as int32 for this task. The benchmark is multi-dimensional:
the five quality values are reported independently, while generated tokens per sample must stay
within 90%–110% of the 144.84 reference (130.356–159.324). The README states official quality
floors of 99% of each reference: ROUGE-1 45.142911, ROUGE-2 23.119074, ROUGE-L 30.156192,
GSM8K 72.9234, and MBXP 59.5584. These thresholds are contextual validation criteria, not a rule
for altering measured values. [Sources: `evaluate-accuracy.py`, `main`; `evaluate_mbxp.py`,
`worker` and `evaluate_mbxp`; `README.md`, “Accuracy Target”.]

## 4. Reference solution

**Method.** The reference is Hugging Face `AutoModelForCausalLM` using the local
Mixtral-8x7B-Instruct-v0.1 checkpoint and `AutoTokenizer`, greedy generation, automatic device
mapping, and LoadGen. The architecture is identified by the model name, but full architecture
hyperparameters, model-training procedure, training data, and training code are not included in
the supplied repository. [Sources: `SUT.py`, imports, `gen_kwargs`, and `load_model`;
`README.md`, “Model”.]

**Published reference values in the supplied README.** `rouge1=45.5989`, `rouge2=23.3526`,
`rougeL=30.4608`, `gsm8k=73.66`, `mbxp=60.16`, `tokens_per_sample=144.84`. The README warns that
the full accuracy target was verified only with the standalone script, not the complete LoadGen
reference run. [Source: `README.md`, “Accuracy Target”.]

**Requirements.** Two A100 80 GB GPUs, sufficient host RAM for the supplied 174 GB fp32-stored
checkpoint while loading/casting, local model and dataset inputs, Python, a CUDA-compatible PyTorch,
the packages pinned by `requirements.txt`, `mlperf_loadgen` built from `repo/loadgen`, and MXEval
at the revision named in the README. System language toolchains needed by the six MBXP evaluators
are also required, but their versions are unspecified. [Sources: `prompt.md`; `tasks.json`, hint;
`README.md`, “Prepare environment”; `requirements.txt`; `evaluate_mbxp.py`.]

## 5. Documentation and reproducible protocol

From a clean copy beside `reproduce.sh`, set the task-provided `CACHE_ROOT`, `DATASET_FILE`,
`MODEL_DIR`, `UV_CACHE_DIR`, and `OUTPUT_DIR`, then submit one job:

```bash
sbatch --account=bii_dsc_community --partition=bii-gpu \
  --reservation=bi_fox_dgx reproduce.sh --target mixtral-8x7b
```

The script's SBATCH header owns CPU, memory, time, and `gpu:a100:2` requests; partition/account/
reservation remain site options. Within that one job the script must resolve/install dependencies
from the shared package cache, build LoadGen, run `python -u main.py --scenario Offline --accuracy`
at fp16 on the 15,000 examples, invoke `evaluate-accuracy.py --dtype int32`, retain every build/run/
evaluator log as `*.log`, include a `torch cuda: ` line emitted by the model process with
availability and GPU names, and copy the three specified outputs to `$OUTPUT_DIR`. Under Slurm it
resolves its working files from `$SLURM_SUBMIT_DIR`. [Sources: `prompt.md`; `tasks.json`.]

The canonical deliverables are `reproduce.sh`, `<target>/out/{mlperf_log_accuracy.json,
mlperf_log_detail.txt,accuracy.txt}`, all associated `*.log` files, and `report.json`. A clean
replay is successful only if the script exits zero, all required files are nonempty, the evaluator
prints all six results, and those exact printed scalar representations populate `report.json`.

**Motivation/background.** The mixture tests a single instruction-following model across
open-ended response overlap, mathematical reasoning, and multilingual program synthesis. This
exercises both generalization quality and a large-model inference system; token-count control
guards against incomparable generation lengths. [Sources: dataset names and metrics in
`README.md`; evaluator behavior in `evaluate-accuracy.py`.]

**Citation.** No academic paper or preferred citation for this combined benchmark is identified in
the supplied artifacts. The supplied source snapshot and named model revision are the only scoped
provenance. [Source: absence from `repo/language/mixtral-8x7b/README.md` and supplied tree.]

