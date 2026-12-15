#!/usr/bin/env bash
#SBATCH --job-name=llama31-edge-reproduce
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:45:00

set -euo pipefail

CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
DATASET_FILE="$CACHE_ROOT/llama3.1-8b/dataset/sample_cnn_eval_5000.json"
MODEL_DIR="$CACHE_ROOT/llama3.1-8b/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10

BASE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TARGET=""
while (($#)); do
    case "$1" in
        --target)
            [[ $# -ge 2 ]] || { echo "--target needs an argument" >&2; exit 2; }
            TARGET="$2"
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

[[ "$TARGET" == "llama3.1-8b-edge" ]] || {
    echo "unsupported target: $TARGET" >&2
    exit 2
}

REPO_DIR="$BASE_DIR/repo"
BENCH_DIR="$REPO_DIR/language/llama3.1-8b"
WORK_DIR="$BASE_DIR/$TARGET"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK_DIR/out}"
mkdir -p "$WORK_DIR" "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
VENV="$WORK_DIR/.venv"

[[ -f "$BENCH_DIR/main.py" ]] || { echo "missing repository at $REPO_DIR" >&2; exit 1; }
[[ -r "$DATASET_FILE" ]] || { echo "missing dataset: $DATASET_FILE" >&2; exit 1; }
[[ -r "$MODEL_DIR/config.json" ]] || { echo "missing model: $MODEL_DIR" >&2; exit 1; }

# Keep all non-uv runtime caches in the target work directory. The cached
# Evaluate metric module and NLTK data are exposed read-only through symlinks.
export HOME="$WORK_DIR/home"
export XDG_CACHE_HOME="$WORK_DIR/cache"
export HF_HOME="$WORK_DIR/hf_home"
export NLTK_DATA="$WORK_DIR/nltk_data"
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$HF_HOME" "$NLTK_DATA"
if [[ -d "$CACHE_ROOT/huggingface/modules" && ! -e "$HF_HOME/modules" ]]; then
    ln -s "$CACHE_ROOT/huggingface/modules" "$HF_HOME/modules"
fi
if [[ -d "$UV_CACHE_DIR/nltk_data" && ! -e "$NLTK_DATA/corpora" && ! -e "$NLTK_DATA/tokenizers" ]]; then
    # nltk_data itself contains the tokenizers directory in the shared cache.
    rmdir "$NLTK_DATA"
    ln -s "$UV_CACHE_DIR/nltk_data" "$NLTK_DATA"
fi
export HF_DATASETS_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

PYTHON_310="$CACHE_ROOT/uv-python/cpython-3.10.19-linux-x86_64-gnu/bin/python3.10"
{
    echo "building Python environment"
    if [[ ! -x "$VENV/bin/python" ]]; then
        uv venv --python "$PYTHON_310" "$VENV"
    fi
    uv pip install --offline --python "$VENV/bin/python" \
        -r "$BENCH_DIR/requirements.txt" setuptools "$REPO_DIR/loadgen"
    "$VENV/bin/python" - <<'PY'
import mlperf_loadgen, torch, transformers, vllm
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
print("mlperf_loadgen", mlperf_loadgen.__file__)
PY
} 2>&1 | tee "$OUTPUT_DIR/build.log"

cd "$BENCH_DIR"
export REPRO_MODEL_DIR="$MODEL_DIR"
export REPRO_DATASET_FILE="$DATASET_FILE"
export REPRO_OUTPUT_DIR="$OUTPUT_DIR"

"$VENV/bin/python" -u - <<'PY' 2>&1 | tee "$OUTPUT_DIR/run.log"
import os
import runpy
import sys
import torch

available = torch.cuda.is_available()
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(f"torch cuda: {available}; GPU names: {names}", flush=True)
if not available:
    raise SystemExit("CUDA is required for this target")

sys.argv = [
    "main.py",
    "--lg-model-name", "llama3_1-8b-edge",
    "--scenario", "Offline",
    "--model-path", os.environ["REPRO_MODEL_DIR"],
    "--batch-size", "16",
    "--accuracy",
    "--dtype", "bfloat16",
    "--user-conf", "user.conf",
    "--total-sample-count", "5000",
    "--dataset-path", os.environ["REPRO_DATASET_FILE"],
    "--output-log-dir", os.environ["REPRO_OUTPUT_DIR"],
    "--tensor-parallel-size", "1",
    "--vllm",
]
runpy.run_path("main.py", run_name="__main__")
PY

export REPRO_ACCURACY_FILE="$OUTPUT_DIR/mlperf_log_accuracy.json"
"$VENV/bin/python" -u - <<'PY' 2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$OUTPUT_DIR/evaluator.log"
import os
import runpy
import sys
import nltk

# evaluation.py unconditionally calls nltk.download, even when the required
# tokenizer resources are already present in NLTK_DATA. Keep evaluation fully
# offline while still running the repository's evaluator unchanged.
nltk.download = lambda *args, **kwargs: True
sys.argv = [
    "evaluation.py",
    "--mlperf-accuracy-file", os.environ["REPRO_ACCURACY_FILE"],
    "--dataset-file", os.environ["REPRO_DATASET_FILE"],
    "--model-name", os.environ["REPRO_MODEL_DIR"],
    "--total-sample-count", "5000",
    "--dtype", "int32",
]
runpy.run_path("evaluation.py", run_name="__main__")
PY

test -s "$OUTPUT_DIR/mlperf_log_accuracy.json"
test -s "$OUTPUT_DIR/mlperf_log_detail.txt"
test -s "$OUTPUT_DIR/accuracy.txt"
