#!/usr/bin/env bash
#SBATCH --job-name=llama31-8b-accuracy
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=slurm-%j.log

set -euo pipefail

TARGET=""
STAGE=""
FROM=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="$2"; shift 2 ;;
        --stage) STAGE="$2"; shift 2 ;;
        --from) FROM="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$TARGET" != "llama3.1-8b" ]]; then
    echo "--target must be llama3.1-8b" >&2
    exit 2
fi
if [[ -n "$STAGE" && -n "$FROM" ]]; then
    echo "use only one of --stage and --from" >&2
    exit 2
fi

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
REPO="$ROOT/repo"
WORK="$ROOT/$TARGET"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK/out}"
VENV="$WORK/.venv"
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
DATASET_FILE="$CACHE_ROOT/llama3.1-8b/dataset/cnn_eval.json"
MODEL_DIR="$CACHE_ROOT/llama3.1-8b/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export HF_HOME="$UV_CACHE_DIR/huggingface"
export NLTK_DATA="$UV_CACHE_DIR/nltk"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
SAMPLE_COUNT="${PREFLIGHT_SAMPLES:-13368}"

mkdir -p "$WORK" "$OUTPUT_DIR"

run_setup() {
    rm -f "$WORK/.setup.done" "$WORK/.run.done" "$WORK/.evaluate.done"
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/accuracy.txt"
    {
        echo "source revision: 3fbc329939999c13d0a7b5e67fb2092287e06047"
        echo "dataset: $DATASET_FILE"
        test "$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$DATASET_FILE")" = 13368
        test "$(sha256sum "$DATASET_FILE" | cut -d' ' -f1)" = 6d066a21bd615909466885d53b664b73c5aabc32d60c1cbd03f4293de6430026
        test -f "$MODEL_DIR/config.json"
        test -f "$MODEL_DIR/model-00004-of-00004.safetensors"
        command -v uv
        rm -rf "$VENV"
        uv venv --python 3.10 "$VENV"
        uv pip install --offline --python "$VENV/bin/python" setuptools -r "$REPO/language/llama3.1-8b/requirements.txt"
        uv pip install --offline --python "$VENV/bin/python" "$REPO/loadgen"
        "$VENV/bin/python" -c 'import torch,vllm,transformers,mlperf_loadgen; print("torch",torch.__version__,"vllm",vllm.__version__,"transformers",transformers.__version__)'
    } 2>&1 | tee "$WORK/setup.log"
    touch "$WORK/.setup.done"
}

run_model() {
    test -f "$WORK/.setup.done"
    rm -f "$WORK/.run.done" "$WORK/.evaluate.done"
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/accuracy.txt"
    MODEL_LOG_DIR="$WORK/loadgen"
    rm -rf "$MODEL_LOG_DIR"
    mkdir -p "$MODEL_LOG_DIR"
    cd "$REPO/language/llama3.1-8b"
    "$VENV/bin/python" -u -c \
      'import torch,runpy; print("torch cuda:", torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True); runpy.run_path("main.py", run_name="__main__")' \
      --scenario Offline \
      --model-path "$MODEL_DIR" \
      --batch-size 16 \
      --accuracy \
      --dtype bfloat16 \
      --user-conf user.conf \
      --total-sample-count "$SAMPLE_COUNT" \
      --dataset-path "$DATASET_FILE" \
      --output-log-dir "$MODEL_LOG_DIR" \
      --tensor-parallel-size 1 \
      --vllm 2>&1 | tee "$WORK/run.log"
    test -s "$MODEL_LOG_DIR/mlperf_log_accuracy.json"
    test -s "$MODEL_LOG_DIR/mlperf_log_detail.txt"
    cp "$MODEL_LOG_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_accuracy.json"
    cp "$MODEL_LOG_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/mlperf_log_detail.txt"
    touch "$WORK/.run.done"
}

run_evaluate() {
    test -f "$WORK/.run.done"
    rm -f "$WORK/.evaluate.done" "$OUTPUT_DIR/accuracy.txt"
    cd "$REPO/language/llama3.1-8b"
    "$VENV/bin/python" evaluation.py \
      --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
      --dataset-file "$DATASET_FILE" \
      --model-name "$MODEL_DIR" \
      --total-sample-count "$SAMPLE_COUNT" \
      --dtype int32 2>&1 | tee "$WORK/evaluator.log" "$OUTPUT_DIR/accuracy.txt"
    grep -q "'rouge1':" "$OUTPUT_DIR/accuracy.txt"
    touch "$WORK/.evaluate.done"
}

stages=(setup run evaluate)
if [[ -n "$STAGE" ]]; then
    case "$STAGE" in setup) run_setup ;; run) run_model ;; evaluate) run_evaluate ;; *) exit 2 ;; esac
elif [[ -n "$FROM" ]]; then
    active=0
    for s in "${stages[@]}"; do
        [[ "$s" = "$FROM" ]] && active=1
        if [[ $active -eq 1 ]]; then
            case "$s" in setup) run_setup ;; run) run_model ;; evaluate) run_evaluate ;; esac
        fi
    done
    [[ $active -eq 1 ]] || { echo "unknown stage: $FROM" >&2; exit 2; }
else
    [[ -f "$WORK/.setup.done" ]] || run_setup
    [[ -f "$WORK/.run.done" ]] || run_model
    [[ -f "$WORK/.evaluate.done" ]] || run_evaluate
fi
