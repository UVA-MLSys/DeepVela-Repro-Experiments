#!/usr/bin/env bash
#SBATCH --job-name=llama31-8b-cnndm
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --gres=gpu:a100:1

set -euo pipefail

CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
DATASET_FILE="$CACHE_ROOT/llama3.1-8b/dataset/cnn_eval.json"
MODEL_DIR="$CACHE_ROOT/llama3.1-8b/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10

target=""
from_stage=""
while (($#)); do
    case "$1" in
        --target)
            target="${2:-}"
            shift 2
            ;;
        --from)
            from_stage="${2:-}"
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$target" != "llama3.1-8b" ]]; then
    echo "--target must be llama3.1-8b" >&2
    exit 2
fi
if [[ -n "$from_stage" && "$from_stage" != "build" ]]; then
    echo "--from supports only: build" >&2
    exit 2
fi
if [[ -z "${OUTPUT_DIR:-}" ]]; then
    echo "OUTPUT_DIR must be set" >&2
    exit 2
fi

submit_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
repo_dir="$submit_dir/repo"
if [[ "$OUTPUT_DIR" = /* ]]; then
    output_dir="$OUTPUT_DIR"
else
    output_dir="$submit_dir/$OUTPUT_DIR"
fi
sample_count="${REPRO_SAMPLE_COUNT:-13368}"
if ! [[ "$sample_count" =~ ^[0-9]+$ ]] || ((sample_count < 1 || sample_count > 13368)); then
    echo "REPRO_SAMPLE_COUNT must be an integer from 1 through 13368" >&2
    exit 2
fi
mode=full
if ((sample_count < 13368)); then
    mode="smoke-$sample_count"
fi
state_dir="$(dirname "$output_dir")/.reproduce-$target-$mode"
venv_dir="$state_dir/venv"

if [[ ! -f "$repo_dir/language/llama3.1-8b/main.py" || ! -d "$repo_dir/loadgen" ]]; then
    echo "fresh repository copy not found at $repo_dir" >&2
    exit 2
fi
if [[ ! -r "$DATASET_FILE" || ! -r "$MODEL_DIR/config.json" ]]; then
    echo "required read-only dataset or model is unavailable" >&2
    exit 2
fi

mkdir -p "$output_dir" "$state_dir"
for owned_file in build.log run.log evaluator.log accuracy.txt mlperf_log_accuracy.json mlperf_log_detail.txt mlperf_log_summary.txt mlperf_log_trace.json; do
    rm -f "$output_dir/$owned_file"
done
rm -f "$state_dir/build.ok" "$state_dir/run.ok"

export HF_HOME="$state_dir/huggingface"
export HF_DATASETS_CACHE="$state_dir/huggingface/datasets"
export HF_MODULES_CACHE="$state_dir/huggingface/modules"
export XDG_CACHE_HOME="$state_dir/cache"
export TRITON_CACHE_DIR="$state_dir/cache/triton"
export NLTK_DATA="$UV_CACHE_DIR/nltk"
export TOKENIZERS_PARALLELISM=false

{
    echo "target: $target"
    echo "sample count: $sample_count"
    echo "source: $repo_dir"
    echo "dataset: $DATASET_FILE"
    echo "model: $MODEL_DIR"
    echo "uv cache: $UV_CACHE_DIR"
    echo "started: $(date --iso-8601=seconds)"
    if command -v module >/dev/null 2>&1; then
        module load cuda/12.8.0
    fi
    uv venv --clear --python python3.11 --seed "$venv_dir"
    uv pip install --python "$venv_dir/bin/python" \
        -r "$repo_dir/language/llama3.1-8b/requirements.txt" \
        datasets==2.21.0 pyarrow==17.0.0
    uv pip install --python "$venv_dir/bin/python" "$repo_dir/loadgen"
    "$venv_dir/bin/python" - <<'PY'
import evaluate, mlperf_loadgen, nltk, torch, transformers, vllm
print("imports: ok")
print("torch version:", torch.__version__)
print("vllm version:", vllm.__version__)
print("transformers version:", transformers.__version__)
PY
    echo "finished: $(date --iso-8601=seconds)"
} 2>&1 | tee "$output_dir/build.log"
touch "$state_dir/build.ok"

cd "$repo_dir/language/llama3.1-8b"
{
    "$venv_dir/bin/python" -u -c '
import runpy
import torch
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(f"torch cuda: {torch.cuda.is_available()} {names}", flush=True)
runpy.run_path("main.py", run_name="__main__")
' \
        --scenario Offline \
        --accuracy \
        --vllm \
        --model-path "$MODEL_DIR" \
        --dataset-path "$DATASET_FILE" \
        --dtype bfloat16 \
        --batch-size 16 \
        --tensor-parallel-size 1 \
        --total-sample-count "$sample_count" \
        --user-conf user.conf \
        --output-log-dir "$output_dir"
} 2>&1 | tee "$output_dir/run.log"

if [[ ! -s "$output_dir/mlperf_log_accuracy.json" || ! -s "$output_dir/mlperf_log_detail.txt" ]]; then
    echo "LoadGen did not produce the required accuracy and detail logs" >&2
    exit 1
fi

{
    "$venv_dir/bin/python" -u evaluation.py \
        --mlperf-accuracy-file "$output_dir/mlperf_log_accuracy.json" \
        --dataset-file "$DATASET_FILE" \
        --model-name "$MODEL_DIR" \
        --dtype int32 \
        --total-sample-count "$sample_count"
} 2>&1 | tee "$output_dir/accuracy.txt" "$output_dir/evaluator.log"

grep -q '^torch cuda: ' "$output_dir/run.log"
grep -q "'rouge1':" "$output_dir/accuracy.txt"
grep -q "'gen_len':" "$output_dir/accuracy.txt"
touch "$state_dir/run.ok"
echo "completed target $target at $(date --iso-8601=seconds)" | tee -a "$output_dir/run.log"
