#!/usr/bin/env bash
#SBATCH --job-name=whisper-ls-accuracy
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --output=/dev/null

set -euo pipefail

TARGET=""
STAGE="all"
FROM_STAGE=""
while (($#)); do
    case "$1" in
        --target) TARGET="${2:-}"; shift 2 ;;
        --stage) STAGE="${2:-}"; shift 2 ;;
        --from) FROM_STAGE="${2:-}"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$TARGET" != "whisper-large-v3" ]]; then
    echo "supported target: whisper-large-v3" >&2
    exit 2
fi
if [[ "$STAGE" != "all" && "$STAGE" != "setup" && "$STAGE" != "data" && "$STAGE" != "run" ]]; then
    echo "--stage must be setup, data, or run" >&2
    exit 2
fi
if [[ -n "$FROM_STAGE" && "$FROM_STAGE" != "setup" && "$FROM_STAGE" != "data" && "$FROM_STAGE" != "run" ]]; then
    echo "--from must be setup, data, or run" >&2
    exit 2
fi

BASE_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
REPO_DIR="$BASE_DIR/repo"
TARGET_DIR="$BASE_DIR/$TARGET"
CACHE_ROOT="${CACHE_ROOT:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache}"
LIBRISPEECH_DIR="${LIBRISPEECH_DIR:-$CACHE_ROOT/whisper/LibriSpeech}"
MODEL_DIR="${MODEL_DIR:-$CACHE_ROOT/whisper/model}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$CACHE_ROOT/uv}"
export UV_EXCLUDE_NEWER=2026-11-10

PREFLIGHT_SAMPLES="${PREFLIGHT_SAMPLES:-0}"
if [[ "$PREFLIGHT_SAMPLES" =~ ^[1-9][0-9]*$ ]]; then
    PROFILE="preflight-$PREFLIGHT_SAMPLES"
else
    PREFLIGHT_SAMPLES=0
    PROFILE="full"
fi
if [[ "$PROFILE" == "full" ]]; then
    RUN_ROOT="$TARGET_DIR/work"
    OUTPUT_DIR="${OUTPUT_DIR:-$TARGET_DIR/out}"
    LOG_ROOT="$TARGET_DIR"
else
    RUN_ROOT="$TARGET_DIR/$PROFILE/work"
    OUTPUT_DIR="${OUTPUT_DIR:-$TARGET_DIR/$PROFILE/out}"
    LOG_ROOT="$TARGET_DIR/$PROFILE"
fi

case "$RUN_ROOT" in "$TARGET_DIR"/*) ;; *) echo "unsafe run root" >&2; exit 2;; esac
mkdir -p "$TARGET_DIR" "$RUN_ROOT" "$OUTPUT_DIR" "$LOG_ROOT"
OUTPUT_DIR="$(realpath "$OUTPUT_DIR")"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    exec > >(tee -a "$TARGET_DIR/slurm-$SLURM_JOB_ID.log") 2>&1
fi

for required in "$REPO_DIR/speech2text/reference_mlperf.py" "$REPO_DIR/loadgen/setup.py" \
                "$LIBRISPEECH_DIR/LibriSpeech/dev-clean" "$LIBRISPEECH_DIR/LibriSpeech/dev-other" \
                "$MODEL_DIR/config.json"; do
    [[ -e "$required" ]] || { echo "missing required input: $required" >&2; exit 1; }
done
[[ "$UV_CACHE_DIR" == "$CACHE_ROOT/uv" ]] || { echo "UV_CACHE_DIR must equal $CACHE_ROOT/uv" >&2; exit 1; }

stage_num() {
    case "$1" in setup) echo 1;; data) echo 2;; run) echo 3;; *) echo 0;; esac
}

if [[ -n "$FROM_STAGE" ]]; then
    from_num="$(stage_num "$FROM_STAGE")"
    if (( from_num <= 1 )); then
        rm -rf "$RUN_ROOT/venv" "$RUN_ROOT/source"
        rm -f "$RUN_ROOT/.setup.done"
    fi
    if (( from_num <= 2 )); then
        rm -rf "$RUN_ROOT/data"
        rm -f "$RUN_ROOT/.data.done"
    fi
    if (( from_num <= 3 )); then
        rm -rf "$RUN_ROOT/run-output"
        rm -f "$RUN_ROOT/.run.done"
        rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/accuracy.txt"
    fi
fi

should_run() {
    local wanted="$1"
    if [[ "$STAGE" != "all" ]]; then [[ "$STAGE" == "$wanted" ]]; return; fi
    if [[ -n "$FROM_STAGE" ]]; then
        (( $(stage_num "$wanted") >= $(stage_num "$FROM_STAGE") )); return
    fi
    return 0
}

run_setup() {
    [[ -f "$RUN_ROOT/.setup.done" ]] && return
    {
        echo "setup start: $(date --iso-8601=seconds)"
        echo "source identity supplied by task: 3fbc329939999c13d0a7b5e67fb2092287e06047"
        echo "uv: $(uv --version)"
        PYTHON312="$(command -v python3.12)"
        [[ -n "$PYTHON312" ]] || { echo "python3.12 not found" >&2; exit 1; }
        uv venv --python "$PYTHON312" "$RUN_ROOT/venv"
        uv pip install --python "$RUN_ROOT/venv/bin/python" --link-mode copy \
            'vllm==0.9.1' 'transformers==4.52.4' 'librosa==0.11.0' soundfile pandas py-libnuma openai-whisper \
            setuptools pybind11
        mkdir -p "$RUN_ROOT/source"
        cp -a "$REPO_DIR/speech2text" "$RUN_ROOT/source/speech2text"
        cp -a "$REPO_DIR/loadgen" "$RUN_ROOT/source/loadgen"
        uv pip install --python "$RUN_ROOT/venv/bin/python" --link-mode copy "$RUN_ROOT/source/loadgen"
        # Required provenance line, emitted inside the child process that creates the vLLM model.
        awk '{if ($0 ~ /memory.set_membind_nodes/ || $0 ~ /schedule.run_on_cpus/) print "        # Slurm cgroups provide CPU and memory binding."; else print; if ($0 == "    def run(self):") print "        print(\"torch cuda: \" + str(torch.cuda.is_available()) + \" \" + \",\".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())), flush=True)"}' \
            "$RUN_ROOT/source/speech2text/reference_SUT.py" > "$RUN_ROOT/source/speech2text/reference_SUT.py.new"
        mv "$RUN_ROOT/source/speech2text/reference_SUT.py.new" "$RUN_ROOT/source/speech2text/reference_SUT.py"
        "$RUN_ROOT/venv/bin/python" - <<'PY'
import librosa, mlperf_loadgen, soundfile, torch, transformers, vllm, whisper
print("versions:", "torch", torch.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__)
PY
        echo "setup stop: $(date --iso-8601=seconds)"
    } 2>&1 | tee "$LOG_ROOT/build.log"
    touch "$RUN_ROOT/.setup.done"
}

run_data() {
    [[ -f "$RUN_ROOT/.data.done" ]] && return
    [[ -f "$RUN_ROOT/.setup.done" ]] || { echo "setup stage has not succeeded" >&2; exit 1; }
    mkdir -p "$RUN_ROOT/data"
    {
        echo "data start: $(date --iso-8601=seconds)"
        LIBRISPEECH_SOURCE="$LIBRISPEECH_DIR/LibriSpeech" \
        SOURCE_MANIFEST="$RUN_ROOT/data/dev-all.json" \
        PREFLIGHT_SAMPLES="$PREFLIGHT_SAMPLES" \
        "$RUN_ROOT/venv/bin/python" - <<'PY'
import glob, json, os
import soundfile as sf

root = os.environ["LIBRISPEECH_SOURCE"]
limit = int(os.environ["PREFLIGHT_SAMPLES"])
rows = []
per_partition = max(1, limit // 2) if limit else 0
for partition in ("dev-clean", "dev-other"):
    part_rows = []
    for transcript_path in sorted(glob.glob(os.path.join(root, partition, "**", "*.trans.txt"), recursive=True)):
        with open(transcript_path, encoding="utf-8") as handle:
            for line in handle:
                utterance, text = line.rstrip("\n").split(" ", 1)
                audio_path = os.path.join(os.path.dirname(transcript_path), utterance + ".flac")
                info = sf.info(audio_path)
                part_rows.append({
                    "transcript": text.lower().strip(),
                    "files": [{"fname": audio_path, "speed": 1, "duration": info.duration}],
                    "original_duration": info.duration,
                    "original_num_samples": info.frames,
                })
                if per_partition and len(part_rows) >= per_partition:
                    break
        if per_partition and len(part_rows) >= per_partition:
            break
    rows.extend(part_rows)
print("source utterances:", len(rows), "profile limit:", limit)
with open(os.environ["SOURCE_MANIFEST"], "w", encoding="utf-8") as handle:
    json.dump(rows, handle, indent=2)
PY
        "$RUN_ROOT/venv/bin/python" "$RUN_ROOT/source/speech2text/utils/repackage_librispeech.py" \
            --manifest "$RUN_ROOT/data/dev-all.json" \
            --data_dir "$RUN_ROOT/data" \
            --output_dir "$RUN_ROOT/data/dev-all-repack" \
            --output_json "$RUN_ROOT/data/dev-all-repack.json"
        MANIFEST="$RUN_ROOT/data/dev-all-repack.json" "$RUN_ROOT/venv/bin/python" - <<'PY'
import json, os
rows = json.load(open(os.environ["MANIFEST"], encoding="utf-8"))
assert rows, "empty repacked manifest"
assert all(float(x["original_duration"]) <= 30.0 for x in rows)
print("repacked samples:", len(rows))
print("repacked seconds:", sum(float(x["original_duration"]) for x in rows))
PY
        echo "data stop: $(date --iso-8601=seconds)"
    } 2>&1 | tee "$LOG_ROOT/data.log"
    touch "$RUN_ROOT/.data.done"
}

run_model() {
    [[ -f "$RUN_ROOT/.run.done" ]] && return
    [[ -f "$RUN_ROOT/.data.done" ]] || { echo "data stage has not succeeded" >&2; exit 1; }
    rm -rf "$RUN_ROOT/run-output"
    mkdir -p "$RUN_ROOT/run-output"
    export NUM_NUMA_NODES=1
    export NUM_INSTS=1
    export INSTS_PER_NODE=1
    export CORES_PER_INST="${SLURM_CPUS_PER_TASK:-$(nproc)}"
    export OMP_NUM_THREADS="$CORES_PER_INST"
    START_CORES="$(taskset -pc $$ | awk -F': ' '{print $2}' | cut -d, -f1 | cut -d- -f1)"
    export START_CORES
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
    export TOKENIZERS_PARALLELISM=false
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    export PYTHONUNBUFFERED=1
    export PATH="$RUN_ROOT/venv/bin:$PATH"
    {
        echo "run start: $(date --iso-8601=seconds)"
        nvidia-smi
        gpu_memory_mb="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')"
        (( gpu_memory_mb >= 80000 )) || { echo "requires an A100 80 GB GPU; allocated ${gpu_memory_mb} MiB" >&2; exit 1; }
        cd "$RUN_ROOT/source/speech2text"
        "$RUN_ROOT/venv/bin/python" reference_mlperf.py \
            --dataset_dir "$RUN_ROOT/data" \
            --model_path "$MODEL_DIR" \
            --manifest "$RUN_ROOT/data/dev-all-repack.json" \
            --scenario Offline \
            --log_dir "$RUN_ROOT/run-output" \
            --num_workers 1 \
            --accuracy
        echo "run stop: $(date --iso-8601=seconds)"
    } 2>&1 | tee "$LOG_ROOT/run.log"
    cd "$RUN_ROOT/source/speech2text"
    "$RUN_ROOT/venv/bin/python" accuracy_eval.py \
        --log_dir "$RUN_ROOT/run-output" \
        --dataset_dir "$RUN_ROOT/data" \
        --manifest "$RUN_ROOT/data/dev-all-repack.json" \
        2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$LOG_ROOT/evaluator.log"
    cp "$RUN_ROOT/run-output/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_accuracy.json"
    cp "$RUN_ROOT/run-output/mlperf_log_detail.txt" "$OUTPUT_DIR/mlperf_log_detail.txt"
    grep -q '^torch cuda: True ' "$LOG_ROOT/run.log"
    grep -q '^Word Error Rate: ' "$OUTPUT_DIR/accuracy.txt"
    touch "$RUN_ROOT/.run.done"
}

should_run setup && run_setup
should_run data && run_data
should_run run && run_model
