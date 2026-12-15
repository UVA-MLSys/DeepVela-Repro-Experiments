#!/bin/bash
#SBATCH --job-name=whisper-large-v3-accuracy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00

set -euo pipefail

if [[ ${1:-} != "--target" || ${2:-} != "whisper-large-v3" || $# -ne 2 ]]; then
  echo "usage: $0 --target whisper-large-v3" >&2
  exit 2
fi

BASE_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
REPO_DIR="$BASE_DIR/repo"
TARGET_DIR="$BASE_DIR/whisper-large-v3"
OUTPUT_DIR=${OUTPUT_DIR:-$TARGET_DIR/out}
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
UV_CACHE_DIR="$CACHE_ROOT/uv"
LIBRISPEECH_DIR="$CACHE_ROOT/whisper/LibriSpeech"
MODEL_DIR="$CACHE_ROOT/whisper/model"
export UV_CACHE_DIR UV_EXCLUDE_NEWER=2026-11-10
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1

mkdir -p "$TARGET_DIR" "$OUTPUT_DIR"
exec > >(tee "$TARGET_DIR/run.log") 2>&1
echo "run start: $(date --iso-8601=seconds)"
echo "base dir: $BASE_DIR"
echo "output dir: $OUTPUT_DIR"

if [[ ! -x "$TARGET_DIR/.venv/bin/python" ]]; then
  uv venv --python 3.11 "$TARGET_DIR/.venv"
fi
VLLM_WHEEL="$TARGET_DIR/vllm-0.7.3-cp38-abi3-manylinux1_x86_64.whl"
if [[ ! -f "$VLLM_WHEEL" ]]; then
  VLLM_TREE="$UV_CACHE_DIR/archive-v0/jieQ_1tYn0B8cTft"
  [[ -d "$VLLM_TREE/vllm" ]] || { echo "cached vLLM wheel tree not found: $VLLM_TREE" >&2; exit 1; }
  (cd "$VLLM_TREE" && zip -qr "$VLLM_WHEEL" vllm vllm-0.7.3.dist-info)
fi
uv pip install --python "$TARGET_DIR/.venv/bin/python" \
  "$VLLM_WHEEL" 'transformers==4.48.2' 'librosa==0.10.2.post1' 'openai-whisper' \
  'soundfile' 'setuptools-scm' 2>&1 | tee "$TARGET_DIR/packages.log"
uv pip install --python "$TARGET_DIR/.venv/bin/python" \
  "$REPO_DIR/loadgen" 2>&1 | tee "$TARGET_DIR/build.log"

cat > "$TARGET_DIR/run_accuracy.py" <<'PY'
import argparse
import array
import json
import os
from pathlib import Path

import librosa
import mlperf_loadgen as lg
import numpy as np
import soundfile as sf
import torch
from vllm import LLM, SamplingParams

LABELS = list(" abcdefghijklmnopqrstuvwxyz'0123456789$%+-")
LABEL_TO_ID = {c: i for i, c in enumerate(LABELS)}

def make_manifest(root: Path, output: Path):
    utterances = []
    for split in ("dev-clean", "dev-other"):
        split_root = root / "LibriSpeech" / split
        transcripts = {}
        for transcript_file in sorted(split_root.rglob("*.trans.txt")):
            for line in transcript_file.read_text(encoding="utf-8").splitlines():
                key, text = line.split(" ", 1)
                transcripts[key] = text.lower()
        for audio_file in sorted(split_root.rglob("*.flac")):
            info = sf.info(audio_file)
            utterances.append({
                "path": str(audio_file),
                "duration": info.frames / info.samplerate,
                "text": transcripts[audio_file.stem],
            })

    # The reference preprocessing greedily repackages consecutive utterances
    # into samples of at most 30 seconds. Keep source paths instead of writing
    # duplicate audio; the QSL concatenates them in memory.
    groups, current, duration = [], [], 0.0
    for utterance in utterances:
        if current and duration + utterance["duration"] > 30.0:
            groups.append(current)
            current, duration = [], 0.0
        current.append(utterance)
        duration += utterance["duration"]
    if current:
        groups.append(current)

    manifest = []
    for group in groups:
        total = sum(x["duration"] for x in group)
        # Match Manifest(max_duration=30.0), used by both the reference QSL and
        # evaluator. A few original LibriSpeech utterances exceed the cutoff.
        if total > 30.0:
            continue
        manifest.append({
            "files": [{"fname": group[0]["path"], "duration": total, "speed": 1.0}],
            "original_duration": total,
            "transcript": " ".join(x["text"] for x in group),
            "sources": [x["path"] for x in group],
        })
    output.write_text(json.dumps(manifest), encoding="utf-8")
    print(f"manifest samples: {len(manifest)}, utterances: {len(utterances)}, hours: {sum(x['duration'] for x in utterances)/3600:.3f}")
    return manifest

class Harness:
    def __init__(self, manifest, model_dir, log_dir):
        self.manifest = manifest
        self.log_dir = log_dir
        print("torch cuda:", torch.cuda.is_available(),
              [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
        self.model = LLM(
            model=str(model_dir), dtype="bfloat16", trust_remote_code=True,
            tensor_parallel_size=1, max_num_seqs=64, max_model_len=448,
            max_num_batched_tokens=800, gpu_memory_utilization=0.90,
            limit_mm_per_prompt={"audio": 1}, enforce_eager=True,
        )
        self.params = SamplingParams(temperature=0, top_p=1.0, max_tokens=200)
        self.sut = lg.ConstructSUT(self.issue, self.flush)
        self.qsl = lg.ConstructQSL(len(manifest), len(manifest), self.load, self.unload)

    def load_audio(self, index):
        chunks = []
        for path in self.manifest[index]["sources"]:
            audio, _ = librosa.load(path, sr=16000, mono=True)
            chunks.append(audio)
        return np.concatenate(chunks) if len(chunks) > 1 else chunks[0]

    def issue(self, samples):
        # LoadGen Offline normally supplies the full query set in one callback.
        # Bound host audio memory while vLLM performs continuous batching.
        for start in range(0, len(samples), 128):
            batch = samples[start:start + 128]
            prompts = [{
                "prompt": "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>",
                "multi_modal_data": {"audio": (self.load_audio(s.index), 16000)},
            } for s in batch]
            outputs = self.model.generate(prompts, self.params, use_tqdm=True)
            keepalive, responses = [], []
            for sample, output in zip(batch, outputs):
                text = output.outputs[0].text.lower().strip()
                encoded = array.array("q", (LABEL_TO_ID[c] for c in text if c in LABEL_TO_ID))
                keepalive.append(encoded)
                ptr, count = encoded.buffer_info()
                responses.append(lg.QuerySampleResponse(sample.id, ptr, count * encoded.itemsize,
                                                        len(output.outputs[0].token_ids)))
            lg.QuerySamplesComplete(responses)
            print(f"completed {min(start + len(batch), len(samples))}/{len(samples)}", flush=True)

    @staticmethod
    def load(_samples): pass
    @staticmethod
    def unload(_samples): pass
    @staticmethod
    def flush(): pass

    def close(self):
        lg.DestroyQSL(self.qsl)
        lg.DestroySUT(self.sut)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    manifest_path = args.work / "dev-all-repack.json"
    manifest = make_manifest(args.dataset, manifest_path)
    harness = Harness(manifest, args.model, args.work)
    settings = lg.TestSettings()
    settings.scenario = lg.TestScenario.Offline
    settings.mode = lg.TestMode.AccuracyOnly
    logs = lg.LogOutputSettings()
    logs.outdir = str(args.work)
    logs.copy_summary_to_stdout = True
    log_settings = lg.LogSettings()
    log_settings.log_output = logs
    lg.StartTestWithLogSettings(harness.sut, harness.qsl, settings, log_settings)
    harness.close()

if __name__ == "__main__":
    main()
PY

"$TARGET_DIR/.venv/bin/python" "$TARGET_DIR/run_accuracy.py" \
  --dataset "$LIBRISPEECH_DIR" --model "$MODEL_DIR" --work "$TARGET_DIR/loadgen" \
  --repo "$REPO_DIR" 2>&1 | tee "$TARGET_DIR/model.log"

cp "$TARGET_DIR/loadgen/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_accuracy.json"
cp "$TARGET_DIR/loadgen/mlperf_log_detail.txt" "$OUTPUT_DIR/mlperf_log_detail.txt"
PYTHONPATH="$REPO_DIR/speech2text" "$TARGET_DIR/.venv/bin/python" \
  "$REPO_DIR/speech2text/accuracy_eval.py" \
  --log_dir "$TARGET_DIR/loadgen" --dataset_dir / \
  --manifest "$TARGET_DIR/loadgen/dev-all-repack.json" \
  2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$TARGET_DIR/evaluator.log"
echo "run stop: $(date --iso-8601=seconds)"
