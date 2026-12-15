#!/usr/bin/env bash
#SBATCH --job-name=repro-llama31-8b
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --gres=gpu:a100:1

set -euo pipefail

TARGET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            [[ $# -ge 2 ]] || { echo "--target requires an argument" >&2; exit 2; }
            TARGET="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$TARGET" != "llama3.1-8b" ]]; then
    echo "Unsupported target: ${TARGET:-<none>}" >&2
    exit 2
fi

BASE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_DIR="$BASE_DIR/repo"
WORK_DIR="$BASE_DIR/$TARGET"
CACHE_ROOT="/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache"
DATASET_FILE="$CACHE_ROOT/llama3.1-8b/dataset/cnn_eval.json"
MODEL_DIR="$CACHE_ROOT/llama3.1-8b/model"
UV_CACHE_DIR="$CACHE_ROOT/uv"
UV_EXCLUDE_NEWER="2026-11-10"
export UV_CACHE_DIR UV_EXCLUDE_NEWER

if [[ -z "${OUTPUT_DIR:-}" ]]; then
    OUTPUT_DIR="$WORK_DIR/out"
elif [[ "$OUTPUT_DIR" != /* ]]; then
    OUTPUT_DIR="$BASE_DIR/$OUTPUT_DIR"
fi
export OUTPUT_DIR

LANG_DIR="$WORK_DIR/src/llama3.1-8b"
LOADGEN_DIR="$WORK_DIR/src/loadgen"
VENV_DIR="$WORK_DIR/.venv"
HF_HOME="$WORK_DIR/hf_home"
NLTK_DATA="$WORK_DIR/nltk_data"
export HF_HOME NLTK_DATA
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$OUTPUT_DIR" "$LANG_DIR" "$LOADGEN_DIR" "$HF_HOME" "$NLTK_DATA"
cp -a "$REPO_DIR/language/llama3.1-8b/." "$LANG_DIR/"
cp -a "$REPO_DIR/loadgen/." "$LOADGEN_DIR/"

BUILD_LOG="$OUTPUT_DIR/build.log"
RUN_LOG="$OUTPUT_DIR/run.log"
EVAL_LOG="$OUTPUT_DIR/evaluator.log"
: > "$BUILD_LOG"
: > "$RUN_LOG"
: > "$EVAL_LOG"

{
    echo "Building Python environment"
    PYTHON_BIN="$(uv python find 3.10)"
    echo "Using Python with development headers: $PYTHON_BIN"
    uv venv --clear --python "$PYTHON_BIN" "$VENV_DIR"
    uv pip install --offline --python "$VENV_DIR/bin/python" setuptools
    uv pip install --offline --python "$VENV_DIR/bin/python" -r "$LANG_DIR/requirements.txt"
    uv pip install --offline --python "$VENV_DIR/bin/python" "$LOADGEN_DIR"
    "$VENV_DIR/bin/python" -c 'import mlperf_loadgen, torch, transformers, vllm; print("dependencies ready", torch.__version__, transformers.__version__, vllm.__version__)'
} > >(tee -a "$BUILD_LOG") 2>&1

# evaluate.load("rouge") needs its cached metric implementation. Copy only that
# small cache entry into the run-local HF_HOME so the shared input cache remains
# read-only and the evaluator can create its own lock/state files.
METRIC_CACHE="$CACHE_ROOT/llama3.1-8b-edge/hf_home"
if [[ -d "$METRIC_CACHE/modules/evaluate_modules" ]]; then
    mkdir -p "$HF_HOME/modules" "$HF_HOME/evaluate"
    cp -a "$METRIC_CACHE/modules/evaluate_modules" "$HF_HOME/modules/"
    if [[ -d "$METRIC_CACHE/evaluate/downloads" ]]; then
        cp -a "$METRIC_CACHE/evaluate/downloads" "$HF_HOME/evaluate/"
    fi
fi

SAMPLE_COUNT="${REPRO_SMOKE_SAMPLES:-13368}"
cd "$LANG_DIR"

# runpy keeps the CUDA inventory line and main.py in the same model process.
"$VENV_DIR/bin/python" -u -c \
    'import runpy,sys,torch; print("torch cuda:", torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True); sys.argv=["main.py"]+sys.argv[1:]; runpy.run_path("main.py",run_name="__main__")' \
    --scenario Offline \
    --model-path "$MODEL_DIR" \
    --batch-size 16 \
    --accuracy \
    --dtype bfloat16 \
    --user-conf "$LANG_DIR/user.conf" \
    --total-sample-count "$SAMPLE_COUNT" \
    --dataset-path "$DATASET_FILE" \
    --output-log-dir "$OUTPUT_DIR" \
    --tensor-parallel-size 1 \
    --vllm > >(tee -a "$RUN_LOG") 2>&1

[[ -s "$OUTPUT_DIR/mlperf_log_accuracy.json" ]]
[[ -s "$OUTPUT_DIR/mlperf_log_detail.txt" ]]

# NLTK's trained tokenizer data is not among the provided inputs. The wrapper
# disables network downloads and supplies Punkt's local tokenizer implementation;
# evaluation.py itself still performs decoding, aggregation, and metric reporting.
"$VENV_DIR/bin/python" -u -c \
    'import nltk,runpy,sys; from nltk.tokenize.punkt import PunktSentenceTokenizer; nltk.download=lambda *a,**k: True; _p=PunktSentenceTokenizer(); nltk.sent_tokenize=lambda text,*a,**k: _p.tokenize(text); sys.argv=["evaluation.py"]+sys.argv[1:]; runpy.run_path("evaluation.py",run_name="__main__")' \
    --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
    --dataset-file "$DATASET_FILE" \
    --dtype int32 \
    --model-name "$MODEL_DIR" \
    --total-sample-count "$SAMPLE_COUNT" \
    > >(tee "$OUTPUT_DIR/accuracy.txt" | tee -a "$EVAL_LOG") \
    2> >(tee -a "$EVAL_LOG" >&2)

echo "Completed target $TARGET with $SAMPLE_COUNT samples" | tee -a "$RUN_LOG"
