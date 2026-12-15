#!/usr/bin/env bash
#SBATCH --job-name=edge-agentic-bfcl
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:30:00

set -Eeuo pipefail

TARGET=""
while (($#)); do
  case "$1" in
    --target)
      TARGET="${2:-}"
      shift 2
      ;;
    *)
      echo "usage: $0 --target edge-agentic" >&2
      exit 2
      ;;
  esac
done

if [[ "$TARGET" != "edge-agentic" ]]; then
  echo "unsupported target: ${TARGET:-<empty>}" >&2
  exit 2
fi

BASE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
REPO_DIR="$BASE_DIR/repo"
MODEL_FILE="${MODEL_FILE:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/edge-agentic/bfcl_v4/models/Qwen3.6-27B-Q4_K_M.gguf}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache/uv}"
OUTPUT_DIR="${OUTPUT_DIR:-$BASE_DIR/$TARGET/out}"
UV_EXCLUDE_NEWER=2026-11-10
export UV_CACHE_DIR UV_EXCLUDE_NEWER PYTHONDONTWRITEBYTECODE=1

case "$OUTPUT_DIR" in
  "$BASE_DIR"/*) ;;
  *) echo "OUTPUT_DIR must be inside $BASE_DIR" >&2; exit 2 ;;
esac
[[ -f "$REPO_DIR/pyproject.toml" ]] || { echo "missing repository: $REPO_DIR" >&2; exit 2; }
[[ -r "$MODEL_FILE" ]] || { echo "missing MODEL_FILE: $MODEL_FILE" >&2; exit 2; }
[[ -d "$UV_CACHE_DIR" ]] || { echo "missing UV_CACHE_DIR: $UV_CACHE_DIR" >&2; exit 2; }

RUN_KIND=full
if [[ "${REPRODUCE_SMOKE:-0}" == 1 ]]; then
  RUN_KIND=smoke
fi
TARGET_ROOT="$(dirname "$OUTPUT_DIR")"
WORK_DIR="$TARGET_ROOT/work-$RUN_KIND"

mkdir -p "$OUTPUT_DIR" "$TARGET_ROOT"
# The script owns OUTPUT_DIR. A rerun must not mix old and new scored artifacts.
find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -type f -delete
find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -type d -exec rm -rf -- {} +
rm -rf -- "$WORK_DIR"
mkdir -p "$WORK_DIR"

exec > >(tee "$OUTPUT_DIR/reproduce.log") 2>&1
echo "target=$TARGET run_kind=$RUN_KIND host=$(hostname) started=$(date -Is)"
echo "repo=$REPO_DIR output=$OUTPUT_DIR model=$MODEL_FILE"

if command -v module >/dev/null 2>&1; then
  module load gcc/11.4.0 cuda/12.8.0 cmake/3.28.1
fi

LLAMA_COMMIT=cfff1fc3003239cfe00aca031345107687d30d7b
LLAMA_ARCHIVE="$WORK_DIR/llama.cpp.tar.gz"
LLAMA_SRC="$WORK_DIR/llama.cpp-$LLAMA_COMMIT"
{
  curl --fail --location --retry 3 \
    "https://github.com/ggml-org/llama.cpp/archive/$LLAMA_COMMIT.tar.gz" \
    --output "$LLAMA_ARCHIVE"
  tar -xzf "$LLAMA_ARCHIVE" -C "$WORK_DIR"
} >"$OUTPUT_DIR/source.log" 2>&1

{
  cmake -S "$LLAMA_SRC" -B "$LLAMA_SRC/build" \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA_SRC/build" --config Release -j "${SLURM_CPUS_PER_TASK:-8}" \
    --target llama-server
} >"$OUTPUT_DIR/build.log" 2>&1
LLAMA_SERVER="$LLAMA_SRC/build/bin/llama-server"
[[ -x "$LLAMA_SERVER" ]] || { echo "llama-server build did not produce $LLAMA_SERVER"; exit 1; }

VENV="$WORK_DIR/venv"
{
  uv venv --python 3.12 "$VENV"
  UV_PROJECT_ENVIRONMENT="$VENV" uv sync --directory "$REPO_DIR" \
    --extra bfcl --frozen --no-dev --python "$VENV/bin/python"
  "$VENV/bin/inference-endpoint" --help >/dev/null
} >"$OUTPUT_DIR/environment.log" 2>&1

CONFIG="$WORK_DIR/online_edge_full_run.yaml"
cp "$REPO_DIR/examples/11_Edge_Agentic_Example/online_edge_full_run.yaml" "$CONFIG"
JOB_NUM="${SLURM_JOB_ID:-$$}"
PORT=$((18080 + JOB_NUM % 20000))
REPORT_DIR="$WORK_DIR/report"
export CONFIG PORT REPORT_DIR RUN_KIND
"$VENV/bin/python" - <<'PY' >"$OUTPUT_DIR/configure.log" 2>&1
import os
from pathlib import Path
import yaml

path = Path(os.environ["CONFIG"])
cfg = yaml.safe_load(path.read_text())
cfg["endpoint_config"]["endpoints"] = [f"http://127.0.0.1:{os.environ['PORT']}"]
cfg["report_dir"] = os.environ["REPORT_DIR"]
# Accuracy-only does not consume client-side token metrics. Avoid an otherwise
# unnecessary tokenizer registry/download probe; this does not affect requests
# or BFCL scoring (the source config documents only empty ISL/OSL/TPOT blocks).
cfg["model_params"]["tokenizer_name"] = None
if os.environ["RUN_KIND"] == "smoke":
    generated = next(d for d in cfg["datasets"] if d["name"] == "bfcl_v4::function_calling")
    generated["generate_params"]["category_sample_pct"] = {
        "non_live": 0.1,
        "live": 0.1,
        "hallucination": 0.1,
    }
    generated["generate_params"]["subset_floor"] = 1
path.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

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
  --host 127.0.0.1 --port "$PORT" \
  --ctx-size 32768 \
  -np 1 \
  --reasoning off \
  --flash-attn on \
  --n-gpu-layers 99 \
  --seed 42 \
  >"$OUTPUT_DIR/llama-server.log" 2>&1 &
SERVER_PID=$!

ready=0
for _ in $(seq 1 180); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "llama-server exited during startup" >&2
    exit 1
  fi
  if curl --fail --silent "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
    ready=1
    break
  fi
  sleep 2
done
[[ "$ready" == 1 ]] || { echo "llama-server readiness timed out" >&2; exit 1; }

run_start=$(date +%s)
(
  # Accuracy-only dataset generation is cwd-independent (documented in the
  # example README); keep its dataset_cache in this script-owned work tree.
  cd "$WORK_DIR"
  "$VENV/bin/inference-endpoint" benchmark from-config \
    --config "$CONFIG" --accuracy-only
) >"$OUTPUT_DIR/run.log" 2>&1
run_end=$(date +%s)
echo "benchmark_elapsed_seconds=$((run_end-run_start))"

RESULTS="$REPORT_DIR/accuracy/accuracy_results.json"
[[ -s "$RESULTS" ]] || { echo "missing evaluator output: $RESULTS" >&2; exit 1; }
[[ -s "$REPORT_DIR/config.yaml" ]] || { echo "missing resolved config: $REPORT_DIR/config.yaml" >&2; exit 1; }
cp "$RESULTS" "$OUTPUT_DIR/accuracy_results.json"
cp "$REPORT_DIR/config.yaml" "$OUTPUT_DIR/config.yaml"

export RESULTS TARGET BASE_DIR OUTPUT_DIR
"$VENV/bin/python" - <<'PY' | tee "$OUTPUT_DIR/evaluator.log"
import json
import os
from pathlib import Path

data = json.loads(Path(os.environ["RESULTS"]).read_text())
entry = next(x for x in data["accuracy_scores"] if x["dataset_name"] == "bfcl_v4::function_calling")
breakdown = entry["breakdown"]
overall = breakdown["overall_accuracy"]
normalized = breakdown["normalized_single_turn_score"]
print(f"overall_accuracy={overall}")
print(f"normalized_single_turn_score={normalized}")
if os.environ.get("RUN_KIND", "full") == "full":
    report_path = Path(os.environ["BASE_DIR"]) / "report.json"
    report_path.write_text(json.dumps({os.environ["TARGET"]: {
        "overall_accuracy": overall,
        "normalized_single_turn_score": normalized,
    }}, separators=(",", ":")) + "\n")
PY

touch "$TARGET_ROOT/.${RUN_KIND}.success"
echo "completed=$(date -Is)"
