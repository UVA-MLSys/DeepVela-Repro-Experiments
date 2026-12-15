#!/usr/bin/env bash
#SBATCH --job-name=llama2-70b-accuracy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=a100_80gb
#SBATCH --time=07:30:00

set -euo pipefail

CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
DATASET_FILE=${DATASET_FILE_OVERRIDE:-"$CACHE_ROOT/llama2-70b/dataset/open_orca_gpt4_tokenized_llama.sampled_24576.pkl.gz"}
MODEL_DIR="$CACHE_ROOT/llama2-70b/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export HF_HOME="$UV_CACHE_DIR/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NLTK_DATA="$UV_CACHE_DIR/nltk"

TARGET=""
STAGE=""
FROM=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET=${2:?missing target}; shift 2 ;;
        --stage) STAGE=${2:?missing stage}; shift 2 ;;
        --from) FROM=${2:?missing stage}; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ "$TARGET" == "llama2-70b" ]] || { echo "target must be llama2-70b" >&2; exit 2; }
[[ -z "$STAGE" || -z "$FROM" ]] || { echo "use only one of --stage and --from" >&2; exit 2; }

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    ROOT=$(realpath "$SLURM_SUBMIT_DIR")
else
    ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fi
OUTPUT_DIR=${OUTPUT_DIR:-"$ROOT/$TARGET/out"}
OUTPUT_DIR=$(realpath -m "$OUTPUT_DIR")
RUN_ROOT=$(dirname "$OUTPUT_DIR")
WORK_DIR="$RUN_ROOT/work"
VENV="$RUN_ROOT/venv"
SRC="$WORK_DIR/src"
mkdir -p "$OUTPUT_DIR" "$WORK_DIR"

BUILD_MARKER="$RUN_ROOT/.build.success"
RUN_MARKER="$RUN_ROOT/.run.success"
EVAL_MARKER="$RUN_ROOT/.evaluate.success"
BUILD_LOG="$RUN_ROOT/build.log"
RUN_LOG="$RUN_ROOT/run.log"
SERVER_LOG="$RUN_ROOT/server.log"
EVAL_LOG="$RUN_ROOT/evaluator.log"
SAMPLE_COUNT=${SAMPLE_COUNT:-24576}
PORT=${VLLM_PORT:-"$((18000 + (${SLURM_JOB_ID:-0} % 20000)))"}

module load uv >/dev/null 2>&1

build_stage() {
    rm -f "$BUILD_MARKER" "$RUN_MARKER" "$EVAL_MARKER"
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/accuracy.txt"
    rm -rf "$VENV" "$SRC"
    mkdir -p "$SRC"
    {
        echo "stage: build"
        echo "uv: $(uv --version)"
        echo "dataset: $DATASET_FILE"
        echo "model: $MODEL_DIR"
        test -r "$DATASET_FILE"
        test -r "$MODEL_DIR/config.json"
        cp -a "$ROOT/repo/language/llama2-70b/." "$SRC/"
        # Preserve native greedy generation and exact generated token IDs in API mode.
        sed -i '/"max_tokens": 1024,/a\            "temperature": 0,' "$SRC/SUT_API.py"
        sed -i '/"temperature": 0,/a\            "return_token_ids": True,' "$SRC/SUT_API.py"
        sed -i 's/resp\["text"\]/resp["token_ids"]/g' "$SRC/SUT_API.py"
        sed -i 's/processed_output = self\.tokenizer(output)\["input_ids"\]/processed_output = output/g' "$SRC/SUT_API.py"
        sed -i 's/unpadded = np\.array(processed_output\[i\])/unpadded = np.array(processed_output[i], dtype=np.int32)/g' "$SRC/SUT_API.py"
        uv venv --python 3.11 "$VENV"
        uv pip install --python "$VENV/bin/python" \
            vllm==0.10.2 transformers==4.55.4 evaluate==0.4.6 rouge-score==0.1.2 nltk==3.9.1 \
            pandas sentencepiece more-itertools mlcommons-loadgen
        "$VENV/bin/python" - <<'PY'
import evaluate, mlperf_loadgen, nltk, pandas, torch, transformers, vllm
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
print("cuda build", torch.version.cuda)
PY
    } >"$BUILD_LOG" 2>&1
    touch "$BUILD_MARKER"
}

stop_server() {
    if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}

run_stage() {
    [[ -f "$BUILD_MARKER" ]] || build_stage
    rm -f "$RUN_MARKER" "$EVAL_MARKER"
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/accuracy.txt"
    rm -rf "$WORK_DIR/loadgen-logs" "$WORK_DIR/run_outputs"
    mkdir -p "$WORK_DIR/loadgen-logs" "$WORK_DIR/run_outputs"
    : >"$RUN_LOG"
    : >"$SERVER_LOG"
    export VLLM_CACHE_ROOT="$WORK_DIR/vllm-cache"
    export VLLM_CONFIG_ROOT="$WORK_DIR/vllm-config"
    mkdir -p "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT"
    trap stop_server EXIT INT TERM
    cd "$SRC"
    "$VENV/bin/python" -u -c '
import os, sys, torch
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(f"torch cuda: {torch.cuda.is_available()} {names}", flush=True)
os.execv(sys.argv[1], sys.argv[1:])
' "$VENV/bin/python" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_DIR" \
        --served-model-name "$MODEL_DIR" \
        --tensor-parallel-size 2 \
        --dtype half \
        --max-model-len 2048 \
        --gpu-memory-utilization 0.92 \
        --max-num-seqs 256 \
        --generation-config vllm \
        --disable-log-requests \
        --host 127.0.0.1 --port "$PORT" >"$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    ready=0
    for _ in $(seq 1 600); do
        if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
        sleep 2
    done
    [[ "$ready" == 1 ]] || { tail -200 "$SERVER_LOG" >&2; return 1; }
    {
        echo "stage: run"
        echo "sample_count: $SAMPLE_COUNT"
        "$VENV/bin/python" -u main.py \
            --scenario Offline \
            --model-path "$MODEL_DIR" \
            --accuracy \
            --user-conf user.conf \
            --total-sample-count "$SAMPLE_COUNT" \
            --dataset-path "$DATASET_FILE" \
            --output-log-dir "$WORK_DIR/loadgen-logs" \
            --dtype float16 \
            --device cuda:0 \
            --vllm \
            --api-server "http://127.0.0.1:$PORT" \
            --api-model-name "$MODEL_DIR"
    } >"$RUN_LOG" 2>&1
    stop_server
    trap - EXIT INT TERM
    test -s "$WORK_DIR/loadgen-logs/mlperf_log_accuracy.json"
    test -s "$WORK_DIR/loadgen-logs/mlperf_log_detail.txt"
    cp "$WORK_DIR/loadgen-logs/mlperf_log_accuracy.json" "$OUTPUT_DIR/"
    cp "$WORK_DIR/loadgen-logs/mlperf_log_detail.txt" "$OUTPUT_DIR/"
    touch "$RUN_MARKER"
}

evaluate_stage() {
    [[ -f "$RUN_MARKER" ]] || run_stage
    rm -f "$EVAL_MARKER" "$OUTPUT_DIR/accuracy.txt"
    cd "$SRC"
    "$VENV/bin/python" evaluate-accuracy.py \
        --checkpoint-path "$MODEL_DIR" \
        --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
        --dataset-file "$DATASET_FILE" \
        --dtype int32 >"$OUTPUT_DIR/accuracy.txt" 2>"$EVAL_LOG"
    cat "$OUTPUT_DIR/accuracy.txt" >>"$EVAL_LOG"
    grep -q "'rouge1':" "$OUTPUT_DIR/accuracy.txt"
    touch "$EVAL_MARKER"
}

run_one() {
    case "$1" in
        build) build_stage ;;
        run) run_stage ;;
        evaluate) evaluate_stage ;;
        *) echo "unknown stage: $1" >&2; exit 2 ;;
    esac
}

if [[ -n "$STAGE" ]]; then
    run_one "$STAGE"
elif [[ -n "$FROM" ]]; then
    case "$FROM" in
        build) build_stage; run_stage; evaluate_stage ;;
        run) run_stage; evaluate_stage ;;
        evaluate) evaluate_stage ;;
        *) echo "unknown stage: $FROM" >&2; exit 2 ;;
    esac
else
    [[ -f "$BUILD_MARKER" ]] || build_stage
    [[ -f "$RUN_MARKER" ]] || run_stage
    [[ -f "$EVAL_MARKER" ]] || evaluate_stage
fi
