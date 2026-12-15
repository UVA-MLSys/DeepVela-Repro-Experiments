#!/usr/bin/env bash
#SBATCH --job-name=edge-agentic-bfcl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

set -euo pipefail

TARGET=""
SMOKE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET="${2:-}"
            shift 2
            ;;
        --smoke)
            SMOKE=1
            shift
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$TARGET" != "edge-agentic" ]]; then
    echo "Expected --target edge-agentic" >&2
    exit 2
fi

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
REPO="$ROOT/repo"
MODEL_FILE="${MODEL_FILE:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/edge-agentic/bfcl_v4/models/Qwen3.6-27B-Q4_K_M.gguf}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv}"
export UV_CACHE_DIR
export UV_EXCLUDE_NEWER=2026-11-10

if [[ "$SMOKE" -eq 1 ]]; then
    WORK_DIR="$ROOT/${TARGET}-preflight"
    OUTPUT_DIR="${OUTPUT_DIR:-$WORK_DIR/out}"
else
    WORK_DIR="$ROOT/$TARGET"
    OUTPUT_DIR="${OUTPUT_DIR:-$WORK_DIR/out}"
fi
export OUTPUT_DIR

mkdir -p "$WORK_DIR" "$OUTPUT_DIR"
# A resumed/requeued invocation keeps expensive successful build artifacts but
# starts the benchmark-owned report atomically from an empty known file set.
rm -rf \
    "$OUTPUT_DIR/accuracy" \
    "$OUTPUT_DIR/metrics" \
    "$OUTPUT_DIR/performance"
rm -f \
    "$OUTPUT_DIR/accuracy_results.json" \
    "$OUTPUT_DIR/config.yaml" \
    "$OUTPUT_DIR/events.jsonl" \
    "$OUTPUT_DIR/report.txt" \
    "$OUTPUT_DIR/sample_idx_map.json"
BUILD_LOG="$OUTPUT_DIR/build.log"
RUN_LOG="$OUTPUT_DIR/run.log"
SERVER_LOG="$OUTPUT_DIR/llama-server.log"
EVALUATOR_LOG="$OUTPUT_DIR/evaluator.log"
: >"$BUILD_LOG"
: >"$RUN_LOG"
: >"$SERVER_LOG"
: >"$EVALUATOR_LOG"

exec > >(tee -a "$RUN_LOG") 2>&1

echo "target=$TARGET smoke=$SMOKE"
echo "root=$ROOT"
echo "work_dir=$WORK_DIR"
echo "output_dir=$OUTPUT_DIR"
echo "slurm_job_id=${SLURM_JOB_ID:-none}"
date --iso-8601=seconds

if [[ ! -d "$REPO/src/inference_endpoint" ]]; then
    echo "Repository not found at $REPO" >&2
    exit 1
fi
if [[ ! -r "$MODEL_FILE" ]]; then
    echo "Model not readable at $MODEL_FILE" >&2
    exit 1
fi

if [[ -f /etc/profile.d/modules.sh ]]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh
fi
module purge
module load gcc/11.4.0 cuda/12.8.0 cmake/3.28.1

{
    echo "Build started: $(date --iso-8601=seconds)"
    echo "Model bytes: $(stat -c %s "$MODEL_FILE")"
    sha256sum "$MODEL_FILE"
    nvidia-smi
    module list
} >>"$BUILD_LOG" 2>&1

LLAMA_DIR="$WORK_DIR/llama.cpp-cfff1fc"
LLAMA_SERVER="$LLAMA_DIR/build/bin/llama-server"
if [[ ! -x "$LLAMA_SERVER" ]]; then
    rm -rf "$LLAMA_DIR"
    mkdir -p "$LLAMA_DIR"
    curl -L --fail --retry 3 --silent --show-error \
        https://codeload.github.com/ggml-org/llama.cpp/tar.gz/cfff1fc \
        -o "$WORK_DIR/llama.cpp-cfff1fc.tar.gz" >>"$BUILD_LOG" 2>&1
    tar -xzf "$WORK_DIR/llama.cpp-cfff1fc.tar.gz" \
        --strip-components=1 -C "$LLAMA_DIR" >>"$BUILD_LOG" 2>&1
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=80 \
        -DCMAKE_BUILD_TYPE=Release >>"$BUILD_LOG" 2>&1
    cmake --build "$LLAMA_DIR/build" --config Release \
        --parallel "${SLURM_CPUS_PER_TASK:-16}" \
        --target llama-server >>"$BUILD_LOG" 2>&1
fi
"$LLAMA_SERVER" --version >>"$BUILD_LOG" 2>&1

VENV="$WORK_DIR/venv"
if [[ ! -x "$VENV/bin/inference-endpoint" ]]; then
    rm -rf "$VENV"
    PYTHON_312=/apps/software/standard/compiler/gcc/11.4.0/llama-cpp-python/0.3.16/bin/python3.12
    if [[ ! -x "$PYTHON_312" ]]; then
        PYTHON_312=3.12
    fi
    uv venv --python "$PYTHON_312" "$VENV" >>"$BUILD_LOG" 2>&1
    uv pip install --python "$VENV/bin/python" \
        --editable "$REPO[bfcl]" >>"$BUILD_LOG" 2>&1
fi
# bfcl-eval pins NumPy 1.26.4, while pyarrow 23+ requires NumPy 2 at import
# time. Keep the scorer's required NumPy and select a compatible Arrow line.
# This remains outside the creation guard so repaired/resumed runs converge.
uv pip install --python "$VENV/bin/python" \
    "numpy==1.26.4" "pyarrow<23" >>"$BUILD_LOG" 2>&1
uv pip show --python "$VENV/bin/python" bfcl-eval numpy >>"$BUILD_LOG" 2>&1
"$VENV/bin/python" -c 'import numpy, pyarrow; print("numpy", numpy.__version__, "pyarrow", pyarrow.__version__)' >>"$BUILD_LOG" 2>&1
"$VENV/bin/inference-endpoint" --help >>"$BUILD_LOG" 2>&1
echo "Build completed: $(date --iso-8601=seconds)" >>"$BUILD_LOG"

CONFIG="$WORK_DIR/online_edge_full_run.yaml"
cp "$REPO/examples/11_Edge_Agentic_Example/online_edge_full_run.yaml" "$CONFIG"
# Tokenizer initialization in the metrics subprocess can exceed the framework's
# 30-second default on a cold process; this supported timeout is non-semantic.
"$VENV/bin/python" - "$CONFIG" <<'PY'
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
s = s.replace(
    "    run_timeout_s: 21600 # 6-hour whole-run deadline",
    "    run_timeout_s: 21600 # 6-hour whole-run deadline\n"
    "    service_ready_timeout_s: 120",
)
p.write_text(s)
PY
if [[ "$SMOKE" -eq 1 ]]; then
    "$VENV/bin/python" - "$CONFIG" <<'PY'
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
s = s.replace("non_live: 62", "non_live: 0.01")
s = s.replace("live: 10", "live: 0.01")
s = s.replace("hallucination: 10", "hallucination: 0.01")
s = s.replace("subset_floor: 25", "subset_floor: 0")
p.write_text(s)
PY
fi

SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

"$LLAMA_SERVER" \
    --model "$MODEL_FILE" \
    --alias Qwen3.6-27B-Q4_K_M \
    --host 127.0.0.1 --port 8080 \
    --ctx-size 32768 \
    -np 1 \
    --reasoning off \
    --flash-attn on \
    --n-gpu-layers 99 \
    --seed 42 >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

ready=0
for _ in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "llama-server exited during startup" >&2
        tail -100 "$SERVER_LOG" >&2
        exit 1
    fi
    if curl --silent --fail http://127.0.0.1:8080/v1/models >/dev/null; then
        ready=1
        break
    fi
    sleep 2
done
if [[ "$ready" -ne 1 ]]; then
    echo "llama-server did not become ready" >&2
    exit 1
fi

export HF_HOME="$WORK_DIR/hf_home"
export HF_HUB_CACHE="$HF_HOME/hub"
export TOKENIZERS_PARALLELISM=false

# The benchmark's metrics service has a fixed 30-second ready timeout. Fetch
# the configured canonical tokenizer before that service starts so a cold cache
# cannot spend its ready window downloading tokenizer files.
"$VENV/bin/python" -c \
    'from transformers import AutoTokenizer; AutoTokenizer.from_pretrained("Qwen/Qwen3.6-27B")' \
    >>"$BUILD_LOG" 2>&1

cd "$WORK_DIR"
"$VENV/bin/inference-endpoint" benchmark from-config \
    --config "$CONFIG" \
    --report-dir "$OUTPUT_DIR" \
    --accuracy-only

cleanup
SERVER_PID=""

RESULTS="$OUTPUT_DIR/accuracy/accuracy_results.json"
if [[ ! -s "$RESULTS" ]]; then
    echo "Missing scorer output: $RESULTS" >&2
    exit 1
fi
cp "$RESULTS" "$OUTPUT_DIR/accuracy_results.json"

"$VENV/bin/python" - "$OUTPUT_DIR/accuracy_results.json" <<'PY' 2>&1 | tee -a "$EVALUATOR_LOG"
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
entry = next(
    x for x in data["accuracy_scores"]
    if x["dataset_name"] == "bfcl_v4::function_calling"
)
breakdown = entry["breakdown"]
print(f"overall_accuracy={breakdown['overall_accuracy']}")
print(f"normalized_single_turn_score={breakdown['normalized_single_turn_score']}")
print(f"scored_samples={entry['total_samples']}")
PY

test -s "$OUTPUT_DIR/config.yaml"
test -s "$OUTPUT_DIR/llama-server.log"
date --iso-8601=seconds
