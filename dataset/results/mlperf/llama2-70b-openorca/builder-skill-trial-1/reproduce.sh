#!/usr/bin/env bash
#SBATCH --job-name=llama2-70b-reproduce
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=07:30:00

set -euo pipefail

TARGET=""
START_STAGE="build"
ONLY_STAGE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="${2:-}"; shift 2 ;;
        --from) START_STAGE="${2:-}"; shift 2 ;;
        --stage) ONLY_STAGE="${2:-}"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$TARGET" != "llama2-70b" ]]; then
    echo "--target must be llama2-70b" >&2
    exit 2
fi
if [[ "$START_STAGE" != "build" && "$START_STAGE" != "run" ]]; then
    echo "--from must be build or run" >&2
    exit 2
fi
if [[ -n "$ONLY_STAGE" && "$ONLY_STAGE" != "build" && "$ONLY_STAGE" != "run" ]]; then
    echo "--stage must be build or run" >&2
    exit 2
fi

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO="$ROOT/repo"
WORK="$ROOT/$TARGET"
SOURCE="$WORK/source"
VENV="$WORK/.venv"
CACHE_ROOT="/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache"
UV_CACHE_DIR="$CACHE_ROOT/uv"
DATASET_FILE="$CACHE_ROOT/llama2-70b/dataset/open_orca_gpt4_tokenized_llama.sampled_24576.pkl.gz"
MODEL_DIR="$CACHE_ROOT/llama2-70b/model"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK/out}"
PREFLIGHT_COUNT="${PREFLIGHT_COUNT:-24576}"

export UV_CACHE_DIR
export UV_EXCLUDE_NEWER=2026-11-10
export HF_HOME="$UV_CACHE_DIR/huggingface"
export HF_DATASETS_CACHE="$UV_CACHE_DIR/huggingface/datasets"
export HUGGINGFACE_HUB_CACHE="$UV_CACHE_DIR/huggingface/hub"
export NLTK_DATA="$UV_CACHE_DIR/nltk"
export TOKENIZERS_PARALLELISM=false

mkdir -p "$WORK"

run_build() {
    if [[ "$VENV" != "$WORK/.venv" || "$SOURCE" != "$WORK/source" ]]; then
        echo "refusing unsafe build cleanup" >&2
        exit 2
    fi
    rm -rf "$VENV" "$SOURCE"
    rm -f "$WORK/build.ok" "$WORK/run.ok"
    {
        echo "build started: $(date --iso-8601=seconds)"
        test -f "$REPO/language/llama2-70b/main.py"
        test -f "$DATASET_FILE"
        test -f "$MODEL_DIR/config.json"
        cp -a "$REPO" "$SOURCE"

        # Preserve the source's declared greedy generation semantics in the
        # repository-supported vLLM API route and emit int32 LoadGen payloads.
        sed -i '/"max_tokens": 1024,/a\            "temperature": 0,' \
            "$SOURCE/language/llama2-70b/SUT_API.py"
        sed -i 's/np.array(processed_output\[i\])/np.array(processed_output[i], dtype=np.int32)/' \
            "$SOURCE/language/llama2-70b/SUT_API.py"
        grep -q '"temperature": 0' "$SOURCE/language/llama2-70b/SUT_API.py"
        grep -q 'dtype=np.int32' "$SOURCE/language/llama2-70b/SUT_API.py"

        uv venv --python 3.11 "$VENV"
        uv pip install --python "$VENV/bin/python" \
            'vllm==0.6.3' 'transformers==4.45.2' \
            'evaluate==0.4.0' 'rouge-score==0.1.2' \
            'datasets==2.14.7' 'pyarrow==14.0.2' \
            'nltk==3.8.1' 'pandas==2.2.3' 'sentencepiece==0.2.0' \
            'more-itertools>=10,<11' 'pybind11==2.11.1' 'setuptools==75.6.0'
        uv pip install --python "$VENV/bin/python" "$SOURCE/loadgen"
        "$VENV/bin/python" -c 'import evaluate, mlperf_loadgen, nltk, pandas, torch, transformers, vllm; print("imports ok", torch.__version__, transformers.__version__, vllm.__version__)'
        echo "build finished: $(date --iso-8601=seconds)"
    } 2>&1 | tee "$WORK/build.log"
    touch "$WORK/build.ok"
}

run_benchmark() {
    test -f "$WORK/build.ok"
    rm -f "$WORK/run.ok"
    if [[ "$OUTPUT_DIR" == "$WORK" || "$OUTPUT_DIR" == "$ROOT" || "$OUTPUT_DIR" == "/" ]]; then
        echo "refusing unsafe output cleanup: $OUTPUT_DIR" >&2
        exit 2
    fi
    rm -rf "$OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
    rm -rf "$WORK/run_outputs"
    mkdir -p "$WORK/run_outputs"

    local run_dataset="$DATASET_FILE"
    local sample_count=24576
    if [[ "$PREFLIGHT_COUNT" != "24576" ]]; then
        if (( PREFLIGHT_COUNT < 4 || PREFLIGHT_COUNT > 512 || PREFLIGHT_COUNT % 4 != 0 )); then
            echo "PREFLIGHT_COUNT must be a multiple of 4 from 4 through 512, or 24576" >&2
            exit 2
        fi
        run_dataset="$WORK/preflight_${PREFLIGHT_COUNT}.pkl.gz"
        "$VENV/bin/python" -c 'import pandas as pd,sys; d=pd.read_pickle(sys.argv[1]); n=int(sys.argv[3]); d.groupby("origin",sort=True).head(n//4).reset_index(drop=True).to_pickle(sys.argv[2],compression="gzip")' "$DATASET_FILE" "$run_dataset" "$PREFLIGHT_COUNT"
        sample_count="$PREFLIGHT_COUNT"
    fi

    cd "$WORK"
    local server_pid=""
    cleanup_server() {
        if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
            kill "$server_pid" 2>/dev/null || true
            wait "$server_pid" 2>/dev/null || true
        fi
    }
    trap cleanup_server EXIT TERM INT

    "$VENV/bin/python" -u -c 'import os,sys,torch; print("torch cuda: " + str(torch.cuda.is_available()) + " " + repr([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]), flush=True); os.execv(sys.argv[1], sys.argv[1:])' \
        "$VENV/bin/vllm" serve "$MODEL_DIR" \
        --served-model-name meta-llama/Llama-2-70b-chat-hf \
        --tensor-parallel-size 2 --dtype float16 --max-model-len 2048 \
        --gpu-memory-utilization 0.92 --max-num-seqs 128 \
        --guided-decoding-backend lm-format-enforcer \
        --disable-log-requests --host 127.0.0.1 --port 8000 \
        > "$WORK/server.log" 2>&1 &
    server_pid=$!

    local ready=0
    for _ in $(seq 1 180); do
        if ! kill -0 "$server_pid" 2>/dev/null; then
            echo "vLLM server exited before readiness" >&2
            tail -100 "$WORK/server.log" >&2
            exit 1
        fi
        if curl -fsS http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 2
    done
    if [[ "$ready" != "1" ]]; then
        echo "vLLM server readiness timeout" >&2
        exit 1
    fi

    cd "$SOURCE/language/llama2-70b"
    "$VENV/bin/python" -u main.py --scenario Offline --accuracy \
        --model-path "$MODEL_DIR" --dataset-path "$run_dataset" \
        --total-sample-count "$sample_count" --dtype float16 --device cuda:0 \
        --user-conf user.conf --output-log-dir "$OUTPUT_DIR" \
        --vllm --api-server http://127.0.0.1:8000 \
        --api-model-name meta-llama/Llama-2-70b-chat-hf \
        2>&1 | tee "$WORK/run.log"

    cleanup_server
    server_pid=""
    trap - EXIT TERM INT

    test -s "$OUTPUT_DIR/mlperf_log_accuracy.json"
    test -s "$OUTPUT_DIR/mlperf_log_detail.txt"
    "$VENV/bin/python" evaluate-accuracy.py \
        --checkpoint-path "$MODEL_DIR" \
        --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
        --dataset-file "$run_dataset" --dtype int32 \
        2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$WORK/evaluator.log"

    grep -q '^torch cuda: ' "$WORK/server.log"
    "$VENV/bin/python" -c 'import json,sys; d=json.load(open(sys.argv[1])); n=int(sys.argv[2]); u={x["qsl_idx"] for x in d}; assert len(u)==n,(len(u),n)' "$OUTPUT_DIR/mlperf_log_accuracy.json" "$sample_count"
    grep -q "'rouge1':" "$OUTPUT_DIR/accuracy.txt"
    grep -q "'rouge2':" "$OUTPUT_DIR/accuracy.txt"
    grep -q "'rougeL':" "$OUTPUT_DIR/accuracy.txt"
    grep -q "'tokens_per_sample':" "$OUTPUT_DIR/accuracy.txt"
    touch "$WORK/run.ok"
}

if [[ "$ONLY_STAGE" == "build" ]]; then
    run_build
elif [[ "$ONLY_STAGE" == "run" ]]; then
    run_benchmark
elif [[ "$START_STAGE" == "build" ]]; then
    run_build
    run_benchmark
else
    run_benchmark
fi
