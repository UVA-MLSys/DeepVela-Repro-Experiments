#!/usr/bin/env bash
#SBATCH --job-name=edge-agentic-bfcl
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --output=edge-agentic-slurm-%j.log
#SBATCH --error=edge-agentic-slurm-%j.log

set -euo pipefail

TARGET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            [[ $# -ge 2 ]] || { echo "--target requires a value" >&2; exit 2; }
            TARGET="$2"
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$TARGET" != "edge-agentic" ]]; then
    echo "unsupported target: ${TARGET:-<empty>}" >&2
    exit 2
fi

# Slurm executes a spooled copy of this script.  The submit directory is the
# stable location shared with the repository and requested output directory.
BASE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_DIR="$BASE_DIR/repo"
WORK_DIR="$BASE_DIR/$TARGET"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK_DIR/out}"
MODEL_FILE="${MODEL_FILE:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/edge-agentic/bfcl_v4/models/Qwen3.6-27B-Q4_K_M.gguf}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv}"
HF_CACHE="$UV_CACHE_DIR/huggingface"
TOKENIZER_ROOT="$HF_CACHE/hub/models--Qwen--Qwen3.6-27B/snapshots"
LLAMA_COMMIT="cfff1fc3003239cfe00aca031345107687d30d7b"
LLAMA_SRC="$WORK_DIR/llama.cpp-cfff1fc"
LLAMA_BUILD="$LLAMA_SRC/build"
LLAMA_SERVER="$LLAMA_BUILD/bin/llama-server"

mkdir -p "$WORK_DIR" "$OUTPUT_DIR"
# Slurm opened this file before the script could create OUTPUT_DIR.  Moving an
# open file is safe; subsequent scheduler writes continue into its new path.
if [[ -n "${SLURM_JOB_ID:-}" && -f "$BASE_DIR/edge-agentic-slurm-$SLURM_JOB_ID.log" ]]; then
    mv "$BASE_DIR/edge-agentic-slurm-$SLURM_JOB_ID.log" "$OUTPUT_DIR/slurm-$SLURM_JOB_ID.log"
fi
BUILD_LOG="$OUTPUT_DIR/build.log"
RUN_LOG="$OUTPUT_DIR/run.log"
SERVER_LOG="$OUTPUT_DIR/llama-server.log"
: > "$BUILD_LOG"
: > "$RUN_LOG"
: > "$SERVER_LOG"

exec 3>&1 4>&2
log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$RUN_LOG" >&3; }
fail() { log "ERROR: $*"; exit 1; }

[[ -d "$REPO_DIR" ]] || fail "repository not found at $REPO_DIR"
[[ -r "$MODEL_FILE" ]] || fail "MODEL_FILE is not readable: $MODEL_FILE"
[[ -d "$UV_CACHE_DIR" ]] || fail "UV cache not found: $UV_CACHE_DIR"
command -v uv >/dev/null || fail "uv is not available"
[[ -x /usr/bin/python3.12 ]] || fail "/usr/bin/python3.12 is not available"

export UV_CACHE_DIR UV_PROJECT_ENVIRONMENT="$WORK_DIR/.venv"
export UV_EXCLUDE_NEWER=2026-11-10 UV_NO_PROGRESS=1
export HF_HOME="$HF_CACHE" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

log "installing the locked project and BFCL extra from the shared cache"
uv sync --project "$REPO_DIR" --python /usr/bin/python3.12 \
    --frozen --extra bfcl --offline >>"$BUILD_LOG" 2>&1

# Load the compiler and CUDA toolkit after dependency installation so module
# initialization cannot alter uv's Python selection.
set +u
source /etc/profile.d/modules.sh
module load gcc/14.2.0 cuda/13.0.2 cmake/4.2.2 >>"$BUILD_LOG" 2>&1
set -u

if [[ ! -d "$LLAMA_SRC/.git" ]]; then
    log "fetching pinned llama.cpp commit $LLAMA_COMMIT"
    git clone --filter=blob:none --no-checkout \
        https://github.com/ggml-org/llama.cpp.git "$LLAMA_SRC" >>"$BUILD_LOG" 2>&1
fi
git -C "$LLAMA_SRC" checkout --detach "$LLAMA_COMMIT" >>"$BUILD_LOG" 2>&1
[[ "$(git -C "$LLAMA_SRC" rev-parse HEAD)" == "$LLAMA_COMMIT" ]] || \
    fail "llama.cpp checkout does not match $LLAMA_COMMIT"
log "building pinned llama-server with CUDA"
cmake -S "$LLAMA_SRC" -B "$LLAMA_BUILD" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >>"$BUILD_LOG" 2>&1
cmake --build "$LLAMA_BUILD" --config Release --target llama-server \
    --parallel "${SLURM_CPUS_PER_TASK:-16}" >>"$BUILD_LOG" 2>&1
[[ -x "$LLAMA_SERVER" ]] || fail "pinned llama-server build failed"
"$LLAMA_SERVER" --version >>"$BUILD_LOG" 2>&1 || true

TOKENIZER_DIR="$(find "$TOKENIZER_ROOT" -mindepth 1 -maxdepth 1 -type d -print -quit)"
[[ -n "$TOKENIZER_DIR" && -r "$TOKENIZER_DIR/tokenizer.json" ]] || \
    fail "cached Qwen3.6-27B tokenizer snapshot is unavailable"

RUN_TAG="${SLURM_JOB_ID:-local}-$(date +%Y%m%dT%H%M%S)-$$"
REPORT_DIR="$WORK_DIR/report-$RUN_TAG"
CONFIG_PATH="$WORK_DIR/online_edge_full_run-$RUN_TAG.yaml"
mkdir -p "$REPORT_DIR"

# Bind to an ephemeral localhost port.  Holding the socket is unnecessary:
# jobs have their own compute node, and llama-server starts immediately below.
PORT="$($UV_PROJECT_ENVIRONMENT/bin/python - <<'PY'
import socket
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    print(sock.getsockname()[1])
PY
)"

export SOURCE_CONFIG="$REPO_DIR/examples/11_Edge_Agentic_Example/online_edge_full_run.yaml"
export CONFIG_PATH REPORT_DIR TOKENIZER_DIR PORT
$UV_PROJECT_ENVIRONMENT/bin/python - <<'PY' >>"$BUILD_LOG" 2>&1
import os
import yaml

with open(os.environ["SOURCE_CONFIG"], encoding="utf-8") as stream:
    config = yaml.safe_load(stream)
config["model_params"]["tokenizer_name"] = os.environ["TOKENIZER_DIR"]
config["endpoint_config"]["endpoints"] = [f"http://127.0.0.1:{os.environ['PORT']}"]
config["report_dir"] = os.environ["REPORT_DIR"]
# A clean GPFS node can spend more than the default 30 seconds importing the
# metrics service's Python stack.  This is only a process-readiness deadline;
# it has no effect on workload generation or scoring.
config["settings"].setdefault("timeouts", {})["service_ready_timeout_s"] = 180
with open(os.environ["CONFIG_PATH"], "w", encoding="utf-8") as stream:
    yaml.safe_dump(config, stream, sort_keys=False)
PY

SERVER_PID=""
cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

log "starting llama-server on port $PORT"
stdbuf -oL -eL "$LLAMA_SERVER" \
    --model "$MODEL_FILE" \
    --alias Qwen3.6-27B-Q4_K_M \
    --host 127.0.0.1 --port "$PORT" \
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
        tail -100 "$SERVER_LOG" | tee -a "$RUN_LOG" >&3
        fail "llama-server exited during startup"
    fi
    if curl --silent --fail --max-time 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
        ready=1
        break
    fi
    sleep 1
done
[[ "$ready" -eq 1 ]] || fail "llama-server did not become ready within 180 seconds"

log "running the full BFCL v4 single-turn accuracy benchmark"
cd "$WORK_DIR"
set +e
"$UV_PROJECT_ENVIRONMENT/bin/inference-endpoint" benchmark from-config \
    --config "$CONFIG_PATH" --accuracy-only >>"$RUN_LOG" 2>&1
benchmark_status=$?
set -e
if [[ "$benchmark_status" -ne 0 ]]; then
    fail "benchmark exited with status $benchmark_status"
fi

RESULTS_PATH="$REPORT_DIR/accuracy/accuracy_results.json"
[[ -s "$RESULTS_PATH" ]] || fail "accuracy_results.json was not produced"
[[ -s "$REPORT_DIR/config.yaml" ]] || fail "resolved config.yaml was not produced"
cp "$RESULTS_PATH" "$OUTPUT_DIR/accuracy_results.json"
cp "$REPORT_DIR/config.yaml" "$OUTPUT_DIR/config.yaml"

log "benchmark complete; requested artifacts copied to $OUTPUT_DIR"
$UV_PROJECT_ENVIRONMENT/bin/python - "$RESULTS_PATH" <<'PY' | tee -a "$RUN_LOG" >&3
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    result = json.load(stream)
entry = next(
    item for item in result["accuracy_scores"]
    if item["dataset_name"] == "bfcl_v4::function_calling"
)
print("overall_accuracy:", entry["breakdown"]["overall_accuracy"])
print("normalized_single_turn_score:", entry["breakdown"]["normalized_single_turn_score"])
PY
