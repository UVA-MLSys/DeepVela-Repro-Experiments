#!/usr/bin/env bash
#SBATCH --job-name=llama31-edge-accuracy
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:a100:1

set -euo pipefail

TARGET=""
STAGE="all"
FROM_STAGE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="${2:-}"; shift 2 ;;
        --stage) STAGE="${2:-}"; shift 2 ;;
        --from) FROM_STAGE="${2:-}"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$TARGET" != "llama3.1-8b-edge" ]]; then
    echo "--target must be llama3.1-8b-edge" >&2
    exit 2
fi
if [[ "$STAGE" != "all" && "$STAGE" != "setup" && "$STAGE" != "run" ]]; then
    echo "--stage must be setup or run" >&2
    exit 2
fi
if [[ -n "$FROM_STAGE" && "$FROM_STAGE" != "setup" && "$FROM_STAGE" != "run" ]]; then
    echo "--from must be setup or run" >&2
    exit 2
fi

BASE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_DIR="$BASE_DIR/repo"
BENCH_DIR="$REPO_DIR/language/llama3.1-8b"
CACHE_ROOT="/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache"
DATASET_FILE="$CACHE_ROOT/llama3.1-8b/dataset/sample_cnn_eval_5000.json"
MODEL_DIR="$CACHE_ROOT/llama3.1-8b/model"
UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_CACHE_DIR UV_EXCLUDE_NEWER=2026-11-10

OUTPUT_DIR="${OUTPUT_DIR:-$BASE_DIR/$TARGET/out}"
if [[ "$OUTPUT_DIR" != /* ]]; then OUTPUT_DIR="$BASE_DIR/$OUTPUT_DIR"; fi
WORK_DIR="$(dirname "$OUTPUT_DIR")/work"
VENV="$WORK_DIR/venv"
RUNTIME_CACHE="$WORK_DIR/cache"
LOADGEN_OUT="$WORK_DIR/loadgen"
export XDG_CACHE_HOME="$RUNTIME_CACHE/xdg"
export HF_HOME="$RUNTIME_CACHE/huggingface"
export NLTK_DATA="$RUNTIME_CACHE/nltk_data"
export TRITON_CACHE_DIR="$RUNTIME_CACHE/triton"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$OUTPUT_DIR" "$WORK_DIR" "$RUNTIME_CACHE" "$NLTK_DATA"

run_setup() {
    rm -f "$WORK_DIR/setup.success"
    {
        date
        echo "repository: $REPO_DIR"
        echo "dataset: $DATASET_FILE"
        echo "model: $MODEL_DIR"
        test -f "$BENCH_DIR/main.py"
        test -f "$DATASET_FILE"
        test -f "$MODEL_DIR/config.json"
        python3 -c 'import json,sys; p=sys.argv[1]; x=json.load(open(p)); assert len(x)==5000, len(x); assert {"input","output","tok_input"} <= set(x[0]); print("dataset samples:", len(x))' "$DATASET_FILE"
        if [[ ! -x "$VENV/bin/python" ]]; then
            uv venv --python 3.10 "$VENV"
        fi
        uv pip install --python "$VENV/bin/python" --offline \
            -r "$BENCH_DIR/requirements.txt" setuptools "$REPO_DIR/loadgen"
        "$VENV/bin/python" - <<'PY'
import evaluate, mlperf_loadgen, nltk, torch, transformers, vllm
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
print("evaluate", evaluate.__version__)
PY
    } 2>&1 | tee "$OUTPUT_DIR/setup.log"
    touch "$WORK_DIR/setup.success"
}

run_benchmark() {
    test -f "$WORK_DIR/setup.success"
    rm -f "$WORK_DIR/run.success" "$WORK_DIR/evaluate.success"
    rm -rf "$LOADGEN_OUT"
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" \
          "$OUTPUT_DIR/mlperf_log_detail.txt" \
          "$OUTPUT_DIR/accuracy.txt" \
          "$OUTPUT_DIR/run.log" "$OUTPUT_DIR/evaluator.log"
    mkdir -p "$LOADGEN_OUT"

    local sample_count="${REPRO_SAMPLE_COUNT:-5000}"
    local batch_size="${REPRO_BATCH_SIZE:-16}"
    (
        cd "$BENCH_DIR"
        "$VENV/bin/python" -u -c '
import runpy, sys, torch
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("torch cuda: " + str(torch.cuda.is_available()) + " " + repr(names), flush=True)
sys.argv = ["main.py"] + sys.argv[1:]
runpy.run_path("main.py", run_name="__main__")
' \
            --lg-model-name llama3_1-8b-edge \
            --scenario Offline \
            --model-path "$MODEL_DIR" \
            --batch-size "$batch_size" \
            --accuracy \
            --dtype bfloat16 \
            --user-conf "$BENCH_DIR/user.conf" \
            --total-sample-count "$sample_count" \
            --dataset-path "$DATASET_FILE" \
            --output-log-dir "$LOADGEN_OUT" \
            --tensor-parallel-size 1 \
            --vllm
    ) 2>&1 | tee "$OUTPUT_DIR/run.log"

    cp "$LOADGEN_OUT/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_accuracy.json"
    cp "$LOADGEN_OUT/mlperf_log_detail.txt" "$OUTPUT_DIR/mlperf_log_detail.txt"
    touch "$WORK_DIR/run.success"

    # Seed Evaluate's writable cache from the provided read-only benchmark cache.
    if [[ ! -d "$HF_HOME/modules/evaluate_modules/metrics/evaluate-metric--rouge" ]]; then
        mkdir -p "$HF_HOME/modules/evaluate_modules/metrics"
        cp -a "$CACHE_ROOT/llama3.1-8b-edge/hf_home/modules/." "$HF_HOME/modules/"
        if [[ -d "$CACHE_ROOT/llama3.1-8b-edge/hf_home/evaluate" ]]; then
            cp -a "$CACHE_ROOT/llama3.1-8b-edge/hf_home/evaluate" "$HF_HOME/"
        fi
    fi
    (
        cd "$BENCH_DIR"
        "$VENV/bin/python" -u evaluation.py \
            --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
            --dataset-file "$DATASET_FILE" \
            --dtype int32 \
            --model-name "$MODEL_DIR" \
            --total-sample-count "$sample_count"
    ) 2>&1 | tee "$OUTPUT_DIR/evaluator.log" "$OUTPUT_DIR/accuracy.txt"
    touch "$WORK_DIR/evaluate.success"
}

if [[ -n "$FROM_STAGE" ]]; then
    if [[ "$FROM_STAGE" == "setup" ]]; then
        run_setup
    fi
    run_benchmark
elif [[ "$STAGE" == "setup" ]]; then
    run_setup
elif [[ "$STAGE" == "run" ]]; then
    run_benchmark
else
    run_setup
    run_benchmark
fi
