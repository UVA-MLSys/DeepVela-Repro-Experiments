#!/usr/bin/env bash
#SBATCH --job-name=sdxl-coco2014
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=03:45:00

set -euo pipefail

TARGET=""
STAGE="all"
FROM=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="$2"; shift 2 ;;
        --stage) STAGE="$2"; shift 2 ;;
        --from) FROM="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ "$TARGET" != "stable-diffusion-xl" ]]; then
    echo "unsupported target: $TARGET" >&2
    exit 2
fi

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO="$ROOT/repo"
if [[ ! -d "$REPO/text_to_image" ]]; then
    echo "repository not found at $REPO" >&2
    exit 1
fi

: "${OUTPUT_DIR:?OUTPUT_DIR must be set}"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
RUN_DIR="$(dirname "$OUTPUT_DIR")"
SOURCE_DIR="$RUN_DIR/source"
VENV_DIR="$RUN_DIR/.venv"
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
DATASET_DIR="$CACHE_ROOT/text_to_image/coco2014"
MODEL_DIR="$CACHE_ROOT/text_to_image/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="$RUN_DIR/huggingface"
export TORCH_HOME="$RUN_DIR/torch"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

build_stage() {
    exec > >(tee "$RUN_DIR/build.log") 2>&1
    echo "build start: $(date --iso-8601=seconds)"
    test "$(wc -l < "$DATASET_DIR/captions/captions.tsv")" -eq 5001
    test "$(find "$DATASET_DIR/validation/data" -type f | wc -l)" -eq 5000
    test -f "$MODEL_DIR/checkpoint_pipe/model_index.json"
    if [[ ! -d "$SOURCE_DIR" ]]; then
        cp -a "$REPO" "$SOURCE_DIR"
    fi
    if [[ ! -f "$RUN_DIR/.build.success" ]]; then
        uv venv --clear --python 3.11 --no-python-downloads "$VENV_DIR"
    fi
    uv pip install --python "$VENV_DIR/bin/python" --offline \
        torch==2.15.0 torchvision==0.29.1 pandas ijson pybind11 \
        -r "$SOURCE_DIR/text_to_image/requirements.txt"
    uv pip install --python "$VENV_DIR/bin/python" --offline --no-build-isolation \
        "$SOURCE_DIR/loadgen"
    touch "$RUN_DIR/.build.success"
    echo "build end: $(date --iso-8601=seconds)"
}

run_stage() {
    exec > >(tee "$RUN_DIR/run.log") 2>&1
    test -f "$RUN_DIR/.build.success"
    local count_args=()
    local dataset_use="$DATASET_DIR"
    if [[ -n "${PREFLIGHT_COUNT:-}" ]]; then
        local subset_dir="$RUN_DIR/preflight-data"
        mkdir -p "$subset_dir/captions"
        sed -n "1,$((PREFLIGHT_COUNT + 1))p" \
            "$DATASET_DIR/captions/captions.tsv" > "$subset_dir/captions/captions.tsv"
        ln -sfn "$DATASET_DIR/latents" "$subset_dir/latents"
        ln -sfn "$DATASET_DIR/validation" "$subset_dir/validation"
        dataset_use="$subset_dir"
        count_args=(--count "$PREFLIGHT_COUNT" --performance-sample-count "$PREFLIGHT_COUNT")
    fi
    rm -f "$RUN_DIR/.run.success"
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" \
        "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/mlperf_log_summary.txt" \
        "$OUTPUT_DIR/results.json"
    "$VENV_DIR/bin/python" - "$SOURCE_DIR/text_to_image" "$dataset_use" \
        "$MODEL_DIR" "$OUTPUT_DIR" "${count_args[@]}" <<'PY'
import os
import runpy
import sys
import torch

source, dataset, model, output, *extra = sys.argv[1:]
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(f"torch cuda: {torch.cuda.is_available()} {names}", flush=True)
os.chdir(source)
sys.path.insert(0, source)
import coco

# LoadGen already serializes every generated image into its accuracy log.  The
# required repository evaluator below is the sole metric pass, so avoid
# retaining all images and scoring them redundantly inside main.py.
coco.PostProcessCoco.add_results = lambda self, results: None
coco.PostProcessCoco.finalize = lambda self, result_dict, ds=None, output_dir=None: result_dict
coco.PostProcessCoco.save_images = lambda self, ids, ds: None
sys.argv = [
    "main.py",
    "--dataset", "coco-1024",
    "--dataset-path", dataset,
    "--profile", "stable-diffusion-xl-pytorch",
    "--accuracy",
    "--model-path", model,
    "--dtype", "fp16",
    "--device", "cuda",
    "--scenario", "Offline",
    "--output", output,
] + extra
runpy.run_path(os.path.join(source, "main.py"), run_name="__main__")
PY
    test -s "$OUTPUT_DIR/mlperf_log_accuracy.json"
    test -s "$OUTPUT_DIR/mlperf_log_detail.txt"
    touch "$RUN_DIR/.run.success"
}

evaluate_stage() {
    exec > >(tee "$RUN_DIR/evaluator.log" "$OUTPUT_DIR/accuracy.txt") 2>&1
    test -f "$RUN_DIR/.run.success"
    rm -f "$RUN_DIR/.evaluate.success"
    "$VENV_DIR/bin/python" "$SOURCE_DIR/text_to_image/tools/accuracy_coco.py" \
        --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
        --caption-path "$DATASET_DIR/captions/captions_source.tsv" \
        --statistics-path "$SOURCE_DIR/text_to_image/tools/val2014.npz" \
        --output-file "$RUN_DIR/coco-results.json" \
        --device gpu
    touch "$RUN_DIR/.evaluate.success"
}

if [[ -n "$FROM" ]]; then
    case "$FROM" in
        build) STAGE=all ;;
        run) STAGE=from-run ;;
        evaluate) STAGE=evaluate ;;
        *) echo "unsupported from stage: $FROM" >&2; exit 2 ;;
    esac
fi

case "$STAGE" in
    build) build_stage ;;
    run) run_stage ;;
    evaluate) evaluate_stage ;;
    all)
        build_stage
        run_stage
        evaluate_stage
        ;;
    from-run)
        run_stage
        evaluate_stage
        ;;
    *) echo "unsupported stage: $STAGE" >&2; exit 2 ;;
esac
