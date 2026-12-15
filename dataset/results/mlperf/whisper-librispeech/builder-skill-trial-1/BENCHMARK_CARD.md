# Whisper large-v3 LibriSpeech LoadGen accuracy benchmark

This benchmark measures English automatic speech-recognition accuracy for Whisper large-v3 on the combined LibriSpeech `dev-clean` and `dev-other` partitions. It fixes the model, BF16 inference precision, dataset preprocessing, MLPerf LoadGen Offline accuracy mode, and corpus word error rate (WER) evaluation so the reference result can be reproduced.

**Scientific motif:** Computational Science & AI  
**AI/ML motif:** Sequence Prediction/Forecasting  
**Computing motif:** Throughput Bound (the required LoadGen scenario is Offline, although throughput is not a reported result in accuracy mode)

Sources for the task contract are `tasks.json` and the source tree under `repo/` at supplied commit identity `3fbc329939999c13d0a7b5e67fb2092287e06047`.

## 1. Problem specification and constraints

**Task.** Given English speech waveforms from the union of LibriSpeech `dev-clean` and `dev-other`, produce an English character-sequence transcription for each LoadGen query and report corpus WER. The task must execute `speech2text/reference_mlperf_accuracy.sh` semantically: Offline scenario, LoadGen `AccuracyOnly` mode, followed by `speech2text/accuracy_eval.py` on LoadGen's accuracy log (`tasks.json`; `repo/speech2text/reference_mlperf_accuracy.sh`; `repo/speech2text/reference_mlperf.py`).

**Inputs.** The original data are LibriSpeech FLAC utterances with `.trans.txt` transcripts. `convert_librispeech.py` converts audio to WAV and lowercases transcripts; `repackage_librispeech.py` groups utterances from the same speaker/chapter prefix into clips no longer than 30 seconds, inserts 0.5 seconds of silence between utterances, and writes mono 16 kHz WAV plus a JSON manifest (`repo/speech2text/utils/convert_librispeech.py`, `preprocessing_utils.py`, and `repackage_librispeech.py`). At inference, `librosa.load(..., sr=16000)` supplies audio and a fixed English transcription prompt (`repo/speech2text/QSL.py`).

The manifest is a JSON array. Each final record contains:

| Field | Meaning |
|---|---|
| `transcript` | Concatenated lower-case reference text. |
| `files` | One-element list describing the repacked WAV. |
| `files[0].fname` | Path to the WAV, interpreted relative to `dataset_dir` when not absolute. |
| `files[0].channels` | `1`. |
| `files[0].sample_rate` | `16000.0` Hz. |
| `files[0].bitdepth` | `16`. |
| `files[0].bitrate` | `256000.0`. |
| `files[0].duration` | Clip duration in seconds. |
| `files[0].num_samples` | Number of audio samples. |
| `files[0].encoding` | `Signed Integer PCM`. |
| `files[0].silent` | Silence flag. |
| `files[0].speed` | `1` (no speed perturbation). |
| `original_duration` | Repacked clip duration in seconds. |
| `original_num_samples` | Repacked clip sample count. |

**Outputs.** For each query, the SUT lowercases and strips generated text, drops characters outside the fixed 43-character label vocabulary, encodes retained character IDs as signed 64-bit integers, and calls `QuerySamplesComplete` (`repo/speech2text/reference_SUT.py`). The benchmark deliverables are `mlperf_log_accuracy.json`, `mlperf_log_detail.txt`, and evaluator stdout in `accuracy.txt` (`tasks.json`).

**System constraints.** Each run uses one NVIDIA A100 80 GB GPU (the task's Platform line). The fixed reference is Whisper large-v3 from `MODEL_DIR`, BF16 in vLLM, tensor parallel size 1, `max_num_seqs=64`, `max_model_len=448`, `max_num_batched_tokens=800`, GPU memory utilization 0.95, greedy decoding (`temperature=0`, `top_p=1.0`), and at most 200 generated tokens (`repo/speech2text/reference_SUT.py`). The supplied model and dataset caches are read-only. Package resolution must use only `UV_CACHE_DIR=$CACHE_ROOT/uv` with `UV_EXCLUDE_NEWER=2026-11-10` (`tasks.json` hint and task instructions).

## 2. Dataset

**Summary and provenance.** LibriSpeech is an English read-speech corpus; this benchmark uses its official `dev-clean` and `dev-other` partitions, approximately ten hours combined (`repo/speech2text/README.md`, “Get Dataset”). The supplied cache contains 2,703 `dev-clean` FLAC files and 2,864 `dev-other` FLAC files (filesystem enumeration under the task-provided `LIBRISPEECH_DIR`), totaling 5,567 original utterances. Preprocessing repackages those utterances into near-30-second samples; `repo/loadgen/mlperf.conf` records 1,633 as Whisper Offline's minimum query count, while the actual generated manifest is authoritative.

**Splits.** This is inference-only evaluation. No training or validation data are part of the target. The canonical evaluation set is the union of two official, separately named LibriSpeech development partitions:

| Partition | Original utterances | Purpose |
|---|---:|---|
| `dev-clean` | 2,703 | Evaluation input, cleaner speech subset. |
| `dev-other` | 2,864 | Evaluation input, more challenging speech subset. |
| Combined evaluation set | 5,567 before repackaging | Sole scored set. |

The two source partitions are distinct directory trees and are combined without augmentation (`repo/speech2text/README.md`, preprocessing commands; supplied dataset filesystem). Repackaging changes query boundaries but not the underlying utterance set.

**Access/version/license.** In this reproduction, access is exclusively through the task-provided read-only `LIBRISPEECH_DIR`; model access is through the task-provided read-only `MODEL_DIR`. `repo/speech2text/README.md` identifies OpenSLR corpus 12 as the upstream dataset and the source cache includes `LibriSpeech/LICENSE.TXT`. The repository provides download and preprocessing scripts, but the source tree has no Git metadata; its version is identified by the task as commit `3fbc329939999c13d0a7b5e67fb2092287e06047`.

**FAIR assessment.** Instances retain LibriSpeech speaker/chapter/utterance filenames (findable); the repository documents the OpenSLR source (accessible); FLAC/WAV, plain transcript files, and JSON are documented interoperable formats; and conversion/repackaging code is supplied (reusable). Exact cached artifacts, paths, and source commit identity are fixed by the task.

**Boundedness.** Augmentation, enrichment, sample removal, or transcript alteration is not permitted. The only allowed transformation is the repository's deterministic conversion and repackaging protocol. Clips longer than 30 seconds are excluded exactly as implemented by `repackage_librispeech.py`; inference samples are loaded at 16 kHz and Whisper's fixed-duration behavior is retained (`repo/speech2text/README.md`, FAQ).

## 3. Performance metric

The sole reported result is **Word Error Rate**, in percent, as printed by `accuracy_eval.py`:

\[
\mathrm{WER}(\%) = 100\,\frac{\sum_i d(\mathcal{N}(h_i),\mathcal{N}(r_i))}{\sum_i |\mathcal{N}(r_i)|},
\]

where `h_i` and `r_i` are hypothesis and reference strings reconstructed from label IDs, `N` is Whisper's `EnglishTextNormalizer` followed by whitespace tokenization, and `d` is word-level Levenshtein distance after the benchmark's compound-word reconciliation of up to three adjacent words (`repo/speech2text/accuracy_eval.py`; `repo/speech2text/helpers.py`; `repo/speech2text/legacy_helpers.py`). This is corpus aggregation, not a mean of per-sample WERs. Lower is better. An empty normalized hypothesis incurs deletions for all reference words. Empty-reference samples add zero denominator words. If the entire corpus has zero normalized reference words, the implementation divides by zero; such a corpus is outside this fixed dataset. There are no ties or multi-objective tradeoffs. Malformed/missing LoadGen records, mismatched data types, or invalid JSON are evaluator errors rather than assigned scores.

`accuracy_eval.py` also prints `accuracy=(1-WER)*100`, but `tasks.json` requests only the exact value following `Word Error Rate:`. The benchmark result must be copied exactly as printed, without rerounding.

## 4. Reference solution

**Method.** The reference is OpenAI Whisper large-v3 served by vLLM using the parameters in Section 1. Audio is paired with `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`. LoadGen issues Offline accuracy queries, vLLM generates text, and the SUT returns label-coded character sequences (`repo/speech2text/QSL.py`; `reference_SUT.py`; `reference_mlperf.py`). Full model architecture metadata and weights are supplied in `MODEL_DIR`; upstream training code/procedure is not defined by this source tree.

**Expected reference.** The repository README documents `Word Error Rate: 2.0671%, accuracy=97.9329%` as its accuracy target (`repo/speech2text/README.md`, “Accuracy Target”). That value is documentary context, not the reproduction result; `report.json` must contain the newly measured value printed by the evaluator.

**Requirements.** One NVIDIA A100 80 GB GPU; Linux; Python; CUDA-capable PyTorch; vLLM; Transformers/OpenAI Whisper tokenizer/normalizer; librosa, soundfile, sox, pandas, NumPy, py-libnuma; and the repository's MLPerf LoadGen extension. The Dockerfile and README specify the original CPU-oriented environment, while this task fixes the GPU platform and cached inputs (`repo/speech2text/Dockerfile`; `README.md`; task instructions).

## 5. Reproducible protocol

From a fresh copy of `repo` placed beside `reproduce.sh`:

1. Export `CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache`, `LIBRISPEECH_DIR=$CACHE_ROOT/whisper/LibriSpeech`, `MODEL_DIR=$CACHE_ROOT/whisper/model`, `UV_CACHE_DIR=$CACHE_ROOT/uv`, and a writable `OUTPUT_DIR`.
2. Submit the standalone script with site scheduling options only: `sbatch -A bii_dsc_community -p bii-gpu --reservation=bi_fox_dgx reproduce.sh --target whisper-large-v3`. Its SBATCH header supplies CPUs, memory, wall time, and one A100.
3. The script resolves its repository through `$SLURM_SUBMIT_DIR`, creates all work under `./whisper-large-v3/`, installs/builds dependencies using only the shared uv cache and cutoff date, preprocesses both dataset partitions, runs the reference semantics in Offline LoadGen accuracy mode at BF16, and evaluates the resulting accuracy log.
4. Verify `OUTPUT_DIR/{mlperf_log_accuracy.json,mlperf_log_detail.txt,accuracy.txt}` and logs under `./whisper-large-v3/`. A model-process log must include a line beginning `torch cuda: ` followed by CUDA availability and GPU names.
5. Copy the exact numeric WER string printed in `accuracy.txt` into `report.json` under `{"whisper-large-v3":{"Word Error Rate":"<value>"}}`.

The implementation may adapt absolute paths and environment setup in the repository's generated shell wrapper, but it must preserve the Python reference's data preprocessing, model settings, LoadGen mode/scenario, response representation, and evaluator. This is required because the checked-in `reference_mlperf_accuracy.sh` hard-codes container paths (`/workspace`, `/data`) and does not pass the task-provided local model path.

## 6. Motivation, background, and citation

Automatic speech recognition maps audio sequences to text sequences. Combining clean and more difficult LibriSpeech development speech tests transcription robustness while LoadGen standardizes query issuance and accuracy-log capture. The fixed card closes local reproducibility gaps between the container-oriented reference wrapper and the task's one-A100, cached-input execution environment (`repo/speech2text/README.md`; `tasks.json`).

The repository attributes the dataset to “OpenSLR LibriSpeech Corpus” and links OpenSLR corpus 12 (`repo/speech2text/README.md`, “Publication/Attribution”). No benchmark-specific academic citation is included in the supplied source tree, so none is asserted here.
