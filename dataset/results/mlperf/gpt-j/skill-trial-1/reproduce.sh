#!/usr/bin/env bash
#SBATCH --job-name=reproduce-gpt-j
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --time=30:00:00

set -euo pipefail

TARGET=""
STAGE="all"
FROM_STAGE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="${2:?missing target id}"; shift 2 ;;
        --stage) STAGE="${2:?missing stage}"; shift 2 ;;
        --from) FROM_STAGE="${2:?missing stage}"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$TARGET" != "gpt-j" ]]; then
    echo "target must be gpt-j" >&2
    exit 2
fi
: "${OUTPUT_DIR:?OUTPUT_DIR must be set}"

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    ROOT_DIR=$(cd "$SLURM_SUBMIT_DIR" && pwd -P)
else
    ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
fi
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(cd "$OUTPUT_DIR" && pwd -P)
TARGET_DIR=$(dirname "$OUTPUT_DIR")
WORK_DIR="$TARGET_DIR/work"
REPO_COPY="$WORK_DIR/repo"
VENV_DIR="$WORK_DIR/venv"
STATE_DIR="$WORK_DIR/state"

CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
DATASET_FILE="$CACHE_ROOT/gpt-j/data/cnn_eval.json"
MODEL_DIR="$CACHE_ROOT/gpt-j/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export HF_HOME="$UV_CACHE_DIR/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export NLTK_DATA="$UV_CACHE_DIR/nltk_data"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export GPTJ_BEAM_SIZE=4

MAX_EXAMPLES="${RUN_MAX_EXAMPLES:-13368}"
if ! [[ "$MAX_EXAMPLES" =~ ^[0-9]+$ ]] || (( MAX_EXAMPLES < 1 || MAX_EXAMPLES > 13368 )); then
    echo "RUN_MAX_EXAMPLES must be between 1 and 13368" >&2
    exit 2
fi

mkdir -p "$WORK_DIR" "$STATE_DIR"

clear_from() {
    case "$1" in
        build)
            rm -rf "$REPO_COPY" "$VENV_DIR"
            rm -f "$STATE_DIR/build.success" "$STATE_DIR/run.success" "$STATE_DIR/evaluate.success"
            rm -f "$OUTPUT_DIR/build.log" "$OUTPUT_DIR/run.log" "$OUTPUT_DIR/evaluator.log" \
                "$OUTPUT_DIR/accuracy.txt" "$OUTPUT_DIR/mlperf_log_accuracy.json" \
                "$OUTPUT_DIR/mlperf_log_detail.txt"
            ;;
        run)
            rm -f "$STATE_DIR/run.success" "$STATE_DIR/evaluate.success"
            rm -f "$OUTPUT_DIR/run.log" "$OUTPUT_DIR/evaluator.log" "$OUTPUT_DIR/accuracy.txt" \
                "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt"
            ;;
        evaluate)
            rm -f "$STATE_DIR/evaluate.success"
            rm -f "$OUTPUT_DIR/evaluator.log" "$OUTPUT_DIR/accuracy.txt"
            ;;
        *) echo "unknown --from stage: $1" >&2; exit 2 ;;
    esac
}

run_build() {
    if [[ -f "$STATE_DIR/build.success" ]]; then
        echo "build stage already complete"
        return
    fi
    (
        set -euo pipefail
        echo "build started: $(date --iso-8601=seconds)"
        echo "source tree: $ROOT_DIR/repo"
        echo "dataset sha256: $(sha256sum "$DATASET_FILE" | awk '{print $1}')"
        echo "model index sha256: $(sha256sum "$MODEL_DIR/pytorch_model.bin.index.json" | awk '{print $1}')"
        cp -a "$ROOT_DIR/repo" "$REPO_COPY"

        # setup.py names this absent header only as a rebuild dependency; no source includes it.
        sed -i '/^[[:space:]]*"trace_generator.h",[[:space:]]*$/d' "$REPO_COPY/loadgen/setup.py"

        GPTJ_DIR="$REPO_COPY/language/gpt-j"
        mkdir -p "$GPTJ_DIR/EleutherAI"
        ln -s "$MODEL_DIR" "$GPTJ_DIR/EleutherAI/gpt-j-6B"

        # This task consumes the supplied processed JSON; simplejson is used only by its downloader.
        sed -i '/^simplejson$/d' "$GPTJ_DIR/requirements.txt"

        # All required NLTK data is pre-provisioned; avoid network-only convenience calls.
        sed -i '/^[[:space:]]*nltk\.download/d' "$GPTJ_DIR/evaluation.py"

        # Required run evidence, taken from the model after its CUDA transfer.
        sed -i '/self\.model\.to(self\.device)/a\            print(f"pytorch device: {next(self.model.parameters()).device}")' \
            "$GPTJ_DIR/backend_PyTorch.py"

        module load uv/0.13.5
        uv --version
        UV_EXCLUDE_NEWER=2026-11-10 uv venv --python 3.11 "$VENV_DIR"
        UV_EXCLUDE_NEWER=2026-11-10 uv pip install --python "$VENV_DIR/bin/python" \
            torch -r "$GPTJ_DIR/requirements.txt" "$REPO_COPY/loadgen"
        "$VENV_DIR/bin/python" - <<'PY'
import accelerate, datasets, evaluate, nltk, torch, transformers
import mlperf_loadgen
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("datasets", datasets.__version__)
print("evaluate", evaluate.__version__)
print("accelerate", accelerate.__version__)
print("nltk", nltk.__version__)
print("loadgen import", mlperf_loadgen.__file__)
assert torch.cuda.is_available(), "CUDA is unavailable in the allocated job"
PY
        touch "$STATE_DIR/build.success"
        echo "build finished: $(date --iso-8601=seconds)"
    ) 2>&1 | tee "$OUTPUT_DIR/build.log"
}

run_benchmark() {
    if [[ -f "$STATE_DIR/run.success" ]]; then
        echo "run stage already complete"
        return
    fi
    [[ -f "$STATE_DIR/build.success" ]] || { echo "build stage is incomplete" >&2; exit 1; }
    (
        set -euo pipefail
        echo "run started: $(date --iso-8601=seconds)"
        echo "samples: $MAX_EXAMPLES"
        nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
        RUN_LOG_DIR="$WORK_DIR/loadgen-logs"
        rm -rf "$RUN_LOG_DIR"
        mkdir -p "$RUN_LOG_DIR"
        cd "$REPO_COPY/language/gpt-j"
        LOG_PATH="$RUN_LOG_DIR" "$VENV_DIR/bin/python" main.py \
            --scenario=Offline \
            --accuracy \
            --gpu \
            --dtype=float32 \
            --model-path="$MODEL_DIR" \
            --dataset-path="$DATASET_FILE" \
            --max_examples="$MAX_EXAMPLES" \
            --user_conf=user.conf
        cp "$RUN_LOG_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_accuracy.json"
        cp "$RUN_LOG_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/mlperf_log_detail.txt"
        touch "$STATE_DIR/run.success"
        echo "run finished: $(date --iso-8601=seconds)"
    ) 2>&1 | tee "$OUTPUT_DIR/run.log"
}

run_evaluate() {
    if [[ -f "$STATE_DIR/evaluate.success" ]]; then
        echo "evaluate stage already complete"
        return
    fi
    [[ -f "$STATE_DIR/run.success" ]] || { echo "run stage is incomplete" >&2; exit 1; }
    (
        set -euo pipefail
        echo "evaluation started: $(date --iso-8601=seconds)"
        cd "$REPO_COPY/language/gpt-j"
        "$VENV_DIR/bin/python" evaluation.py \
            --mlperf-accuracy-file="$OUTPUT_DIR/mlperf_log_accuracy.json" \
            --dataset-file="$DATASET_FILE"
        echo "evaluation finished: $(date --iso-8601=seconds)"
    ) 2>&1 | tee "$OUTPUT_DIR/evaluator.log" "$OUTPUT_DIR/accuracy.txt"
    touch "$STATE_DIR/evaluate.success"
}

if [[ -n "$FROM_STAGE" ]]; then
    clear_from "$FROM_STAGE"
    STAGE="all"
    case "$FROM_STAGE" in
        build) ;;
        run) touch "$STATE_DIR/build.success" ;;
        evaluate) touch "$STATE_DIR/build.success" "$STATE_DIR/run.success" ;;
    esac
fi

case "$STAGE" in
    all)
        if [[ -z "$FROM_STAGE" || "$FROM_STAGE" == build ]]; then run_build; fi
        if [[ -z "$FROM_STAGE" || "$FROM_STAGE" == build || "$FROM_STAGE" == run ]]; then run_benchmark; fi
        run_evaluate
        ;;
    build) run_build ;;
    run) run_benchmark ;;
    evaluate) run_evaluate ;;
    *) echo "unknown --stage: $STAGE" >&2; exit 2 ;;
esac
