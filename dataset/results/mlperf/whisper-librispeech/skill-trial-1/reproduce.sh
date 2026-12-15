#!/usr/bin/env bash
#SBATCH --job-name=whisper-large-v3-accuracy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:50:00
#SBATCH --output=slurm-%j.log
#SBATCH --error=slurm-%j.log

set -euo pipefail

TARGET=""
STAGE="all"
FROM=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="${2:-}"; shift 2 ;;
        --stage) STAGE="${2:-}"; shift 2 ;;
        --from) FROM="${2:-}"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$TARGET" != "whisper-large-v3" ]]; then
    echo "usage: $0 --target whisper-large-v3 [--stage prepare|run] [--from prepare|run]" >&2
    exit 2
fi
if [[ "$STAGE" != "all" && "$STAGE" != "prepare" && "$STAGE" != "run" ]]; then
    echo "invalid stage: $STAGE" >&2
    exit 2
fi
if [[ -n "$FROM" && "$FROM" != "prepare" && "$FROM" != "run" ]]; then
    echo "invalid from stage: $FROM" >&2
    exit 2
fi

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
REPO="$ROOT/repo"
if [[ ! -d "$REPO/speech2text" || ! -d "$REPO/loadgen" ]]; then
    echo "fresh repository must be available at $ROOT/repo" >&2
    exit 1
fi

: "${OUTPUT_DIR:?OUTPUT_DIR must be set}"
mkdir -p "$OUTPUT_DIR"
OUT="$(cd "$OUTPUT_DIR" && pwd)"
if [[ -n "${SLURM_JOB_ID:-}" && -f "$ROOT/slurm-${SLURM_JOB_ID}.log" ]]; then
    mv "$ROOT/slurm-${SLURM_JOB_ID}.log" "$OUT/slurm-${SLURM_JOB_ID}.log"
fi
TARGET_ROOT="${WORK_ROOT:-$ROOT/$TARGET/work}"
WORK="$TARGET_ROOT"
SRC="$WORK/source"
DATA="$WORK/data"
VENV="$WORK/venv"
PREPARED="$WORK/.prepare.success"
RAN="$OUT/.run.success"

exec > >(tee -a "$OUT/driver.log") 2>&1

CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
LIBRISPEECH_DIR="$CACHE_ROOT/whisper/LibriSpeech"
MODEL_DIR="$CACHE_ROOT/whisper/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export HF_HOME="$UV_CACHE_DIR/huggingface"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

clean_from_prepare() {
    if [[ -d "$WORK" ]]; then
        rm -rf "$SRC" "$DATA" "$VENV"
        rm -f "$PREPARED"
    fi
    rm -f "$OUT/mlperf_log_accuracy.json" "$OUT/mlperf_log_detail.txt" \
        "$OUT/mlperf_log_summary.txt" "$OUT/accuracy.txt" "$OUT/evaluator.log" \
        "$OUT/run.log" "$RAN"
}

clean_from_run() {
    rm -f "$OUT/mlperf_log_accuracy.json" "$OUT/mlperf_log_detail.txt" \
        "$OUT/mlperf_log_summary.txt" "$OUT/accuracy.txt" "$OUT/evaluator.log" \
        "$OUT/run.log" "$RAN"
}

if [[ "$FROM" == "prepare" ]]; then clean_from_prepare; fi
if [[ "$FROM" == "run" ]]; then clean_from_run; fi

prepare_stage() {
    if [[ -f "$PREPARED" ]]; then
        echo "prepare stage already complete"
        return
    fi
    mkdir -p "$WORK" "$DATA"
    cp -a "$REPO" "$SRC"

    {
        echo "python environment build start: $(date --iso-8601=seconds)"
        uv venv --python /usr/bin/python3.12 "$VENV"
        uv pip install --offline --python "$VENV/bin/python" \
            'vllm==0.9.2' 'ray[cgraph]==2.59.0' 'transformers==4.52.4' \
            'openai-whisper' \
            'pandas==2.2.2' 'toml==0.10.2' \
            'unidecode==1.3.8' 'inflect==7.3.1' 'librosa==0.10.2' \
            'py-libnuma==1.2' 'numpy==2.0.1' 'sox==1.5.0' 'setuptools-scm'
        LOADGEN_WHEEL=$(find "$UV_CACHE_DIR/sdists-v10/path" -type f \
            -name 'mlcommons_loadgen-6.0.17-cp312-cp312-linux_x86_64.whl' \
            -print -quit)
        [[ -n "$LOADGEN_WHEEL" ]] || { echo "cached LoadGen 6.0.17 wheel not found" >&2; exit 1; }
        uv pip install --offline --python "$VENV/bin/python" "$LOADGEN_WHEEL"
        "$VENV/bin/python" -m pip --version 2>/dev/null || true
        "$VENV/bin/python" - <<'PY'
import importlib.metadata as m
for name in ("torch", "vllm", "transformers", "openai-whisper", "mlcommons-loadgen"):
    print(f"{name}=={m.version(name)}")
PY
        echo "python environment build stop: $(date --iso-8601=seconds)"
    } 2>&1 | tee "$OUT/build.log"

    # The model worker owns CUDA initialization. Keep inference semantics intact
    # while making the requested device evidence explicit and Slurm affinity safe.
    "$VENV/bin/python" - "$SRC/speech2text/reference_SUT.py" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
needle = """    def run(self):
        node_list = tuple([math.floor(node) for node in self.node_list])
        memory.set_membind_nodes(*node_list)
        schedule.run_on_cpus(os.getpid(), *self.core_list)
"""
replacement = """    def run(self):
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        print(f\"torch cuda: {torch.cuda.is_available()} {names}\", flush=True)
        node_list = tuple([math.floor(node) for node in self.node_list])
        print(\"Using Slurm CPU and memory affinity\", flush=True)
"""
if needle not in s:
    raise SystemExit("reference_SUT.py patch context not found")
s = s.replace(needle, replacement)
needle = """    def issue_queries(self, query_samples):
        query_sample_list = []
        for query_sample in query_samples:
            # Continuous batching
            self.query_queue.put([query_sample])
        if len(query_sample_list) > 0:
            self.query_queue.put(query_sample_list)
"""
replacement = """    def issue_queries(self, query_samples):
        # Offline LoadGen supplies the complete query set. Four requests fit
        # the reference 800-token vLLM batch limit at max_tokens=200.
        for start in range(0, len(query_samples), 4):
            self.query_queue.put(query_samples[start:start + 4])
"""
if needle not in s:
    raise SystemExit("reference_SUT.py batching patch context not found")
p.write_text(s.replace(needle, replacement))
PY

    {
        echo "input validation start: $(date --iso-8601=seconds)"
        test -r "$MODEL_DIR/config.json"
        test -r "$MODEL_DIR/model.safetensors"
        clean_flac=$(find "$LIBRISPEECH_DIR/LibriSpeech/dev-clean" -type f -name '*.flac' | wc -l)
        other_flac=$(find "$LIBRISPEECH_DIR/LibriSpeech/dev-other" -type f -name '*.flac' | wc -l)
        echo "dev-clean flac count: $clean_flac"
        echo "dev-other flac count: $other_flac"
        [[ "$clean_flac" -eq 2703 && "$other_flac" -eq 2864 ]]
        (cd "$MODEL_DIR" && md5sum --check whisper-model.md5)

        "$VENV/bin/python" - "$LIBRISPEECH_DIR/LibriSpeech" "$DATA" "${REPRO_SMOKE:-0}" <<'PY'
import json, sys
from pathlib import Path
import soundfile as sf
source, d = Path(sys.argv[1]), Path(sys.argv[2])
smoke = sys.argv[3] == "1"
all_rows = []
for split in ("dev-clean", "dev-other"):
    transcript_files = sorted((source / split).rglob("*.trans.txt"))
    if smoke:
        transcript_files = transcript_files[:1]
    rows = []
    for transcript_file in transcript_files:
        lines = transcript_file.read_text().splitlines()
        if smoke:
            lines = lines[:4]
        for line in lines:
            sample_id, transcript = line.split(" ", 1)
            audio_path = transcript_file.parent / f"{sample_id}.flac"
            info = sf.info(audio_path)
            assert info.samplerate == 16000 and info.channels == 1
            rows.append({
                "transcript": transcript.lower().strip(),
                "files": [{
                    "channels": 1, "sample_rate": 16000.0,
                    "duration": float(info.duration),
                    "num_samples": int(info.frames),
                    "fname": str(audio_path), "speed": 1,
                }],
                "original_duration": float(info.duration),
                "original_num_samples": int(info.frames),
            })
    all_rows.extend(rows)
(d / "dev-all.json").write_text(json.dumps(all_rows, indent=2))
print(f"combined utterances: {len(all_rows)}")
PY
        "$VENV/bin/python" "$SRC/speech2text/utils/repackage_librispeech.py" \
            --manifest "$DATA/dev-all.json" --data_dir "$DATA" \
            --output_dir "$DATA/dev-all-repack" --output_json "$DATA/dev-all-repack.json"
        "$VENV/bin/python" - "$DATA/dev-all-repack.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
assert rows and all(0 < r["original_duration"] <= 30 for r in rows)
print(f"repacked samples: {len(rows)}")
print(f"repacked hours: {sum(r['original_duration'] for r in rows)/3600:.6f}")
PY
        echo "input validation stop: $(date --iso-8601=seconds)"
    } 2>&1 | tee "$OUT/data.log"
    touch "$PREPARED"
}

run_stage() {
    [[ -f "$PREPARED" ]] || { echo "prepare stage has not completed" >&2; exit 1; }
    if [[ -f "$RAN" ]]; then
        echo "run stage already complete"
        return
    fi

    export NUM_NUMA_NODES=1
    export NUM_INSTS=1
    export INSTS_PER_NODE=1
    export CORES_PER_INST="${SLURM_CPUS_PER_TASK:-$(nproc)}"
    export START_CORES="$($VENV/bin/python - <<'PY'
import os
print(min(os.sched_getaffinity(0)))
PY
)"
    export OMP_NUM_THREADS="$CORES_PER_INST"
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export VLLM_USE_V1=0
    export PATH="$VENV/bin:$PATH"

    cd "$SRC/speech2text"
    echo "benchmark start: $(date --iso-8601=seconds)" | tee "$OUT/run.log"
    "$VENV/bin/python" reference_mlperf.py \
        --dataset_dir "$DATA" --model_path "$MODEL_DIR" \
        --manifest "$DATA/dev-all-repack.json" --scenario Offline \
        --log_dir "$OUT" --num_workers 1 --accuracy \
        2>&1 | tee -a "$OUT/run.log"
    echo "benchmark stop: $(date --iso-8601=seconds)" | tee -a "$OUT/run.log"

    "$VENV/bin/python" accuracy_eval.py --log_dir "$OUT" --dataset_dir "$DATA" \
        --manifest "$DATA/dev-all-repack.json" 2>&1 | tee "$OUT/evaluator.log" "$OUT/accuracy.txt"
    test -s "$OUT/mlperf_log_accuracy.json"
    test -s "$OUT/mlperf_log_detail.txt"
    grep -q '^Word Error Rate: ' "$OUT/accuracy.txt"
    grep -q '^torch cuda: ' "$OUT/run.log"
    touch "$RAN"
}

if [[ "$STAGE" == "all" || "$STAGE" == "prepare" ]]; then prepare_stage; fi
if [[ "$STAGE" == "all" || "$STAGE" == "run" ]]; then run_stage; fi
