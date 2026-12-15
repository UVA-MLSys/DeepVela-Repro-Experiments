#!/usr/bin/env bash
#SBATCH --job-name=sdxl-coco-reproduce
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb

set -euo pipefail

TARGET=""
PREFLIGHT=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            [[ $# -ge 2 ]] || { echo "--target requires a value" >&2; exit 2; }
            TARGET="$2"
            shift 2
            ;;
        --preflight)
            PREFLIGHT=1
            shift
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

[[ "$TARGET" == "stable-diffusion-xl" ]] || {
    echo "supported target: stable-diffusion-xl" >&2
    exit 2
}

BASE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SOURCE_REPO="$BASE_DIR/repo"
CACHE_ROOT="${CACHE_ROOT:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache}"
DATASET_DIR="${DATASET_DIR:-$CACHE_ROOT/text_to_image/coco2014}"
MODEL_DIR="${MODEL_DIR:-$CACHE_ROOT/text_to_image/model}"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10

if [[ "$PREFLIGHT" -eq 1 ]]; then
    TARGET_DIR="$BASE_DIR/${TARGET}-preflight"
    EXPECTED_OUTPUT="$TARGET_DIR/out"
    SAMPLE_ARGS=(--count 2)
    DATASET_FOR_RUN="$TARGET_DIR/preflight-data"
    CAPTION_FOR_EVAL="$DATASET_FOR_RUN/captions/captions_source.tsv"
else
    TARGET_DIR="$BASE_DIR/$TARGET"
    EXPECTED_OUTPUT="$TARGET_DIR/out"
    SAMPLE_ARGS=()
    DATASET_FOR_RUN="$DATASET_DIR"
    CAPTION_FOR_EVAL="$DATASET_DIR/captions/captions_source.tsv"
fi

: "${OUTPUT_DIR:=$EXPECTED_OUTPUT}"
OUTPUT_DIR="$(mkdir -p "$OUTPUT_DIR" && cd "$OUTPUT_DIR" && pwd)"
EXPECTED_OUTPUT="$(mkdir -p "$EXPECTED_OUTPUT" && cd "$EXPECTED_OUTPUT" && pwd)"
[[ "$OUTPUT_DIR" == "$EXPECTED_OUTPUT" ]] || {
    echo "OUTPUT_DIR must be $EXPECTED_OUTPUT for this target, got $OUTPUT_DIR" >&2
    exit 2
}

WORK_DIR="$TARGET_DIR/work"
VENV_DIR="$TARGET_DIR/.venv"
PYTHON_INSTALL_DIR="$TARGET_DIR/python"
BUILD_MARKER="$TARGET_DIR/.build.success"
RUN_MARKER="$TARGET_DIR/.run.success"
EVAL_MARKER="$TARGET_DIR/.evaluate.success"
PYTHON_BIN="$VENV_DIR/bin/python"

for required in "$SOURCE_REPO/text_to_image/main.py" \
                "$SOURCE_REPO/text_to_image/tools/accuracy_coco.py" \
                "$SOURCE_REPO/loadgen/setup.py" \
                "$DATASET_DIR/captions/captions.tsv" \
                "$DATASET_DIR/captions/captions_source.tsv" \
                "$DATASET_DIR/latents/latents.pt" \
                "$MODEL_DIR/checkpoint_pipe/model_index.json"; do
    [[ -e "$required" ]] || { echo "missing required input: $required" >&2; exit 1; }
done

if [[ ! -f "$BUILD_MARKER" ]]; then
    {
        echo "stage: build"
        echo "source: $SOURCE_REPO"
        echo "dataset rows: $(( $(wc -l < "$DATASET_DIR/captions/captions.tsv") - 1 ))"
        echo "validation images: $(find "$DATASET_DIR/validation/data" -maxdepth 1 -type f | wc -l)"
        echo "model index: $MODEL_DIR/checkpoint_pipe/model_index.json"
        mkdir -p "$TARGET_DIR"
        rm -rf "$WORK_DIR" "$VENV_DIR" "$PYTHON_INSTALL_DIR"
        cp -a "$SOURCE_REPO" "$WORK_DIR"
        uv python install 3.11 --install-dir "$PYTHON_INSTALL_DIR" --no-bin
        MANAGED_PYTHONS=("$PYTHON_INSTALL_DIR"/cpython-3.11.*-linux-x86_64-gnu/bin/python3.11)
        [[ ${#MANAGED_PYTHONS[@]} -eq 1 && -x "${MANAGED_PYTHONS[0]}" ]] || {
            echo "could not resolve exactly one target-local managed Python 3.11" >&2
            exit 1
        }
        uv venv --python "${MANAGED_PYTHONS[0]}" "$VENV_DIR"
        uv pip install --python "$PYTHON_BIN" \
            'setuptools<76' wheel 'pybind11==2.11.1'
        uv pip install --python "$PYTHON_BIN" \
            'torch==2.4.1' 'torchvision==0.19.1' \
            -r "$WORK_DIR/text_to_image/requirements.txt" \
            pandas pillow tqdm ijson
        CFLAGS='-std=c++14' uv pip install --python "$PYTHON_BIN" \
            "$WORK_DIR/loadgen"
        "$PYTHON_BIN" - <<'PY'
import diffusers, ijson, mlperf_loadgen, open_clip, pandas, scipy, torch, torchvision, transformers
print("python imports: ok")
print("torch version:", torch.__version__)
print("torchvision version:", torchvision.__version__)
print("diffusers version:", diffusers.__version__)
print("transformers version:", transformers.__version__)
PY
        touch "$BUILD_MARKER"
    } 2>&1 | tee "$OUTPUT_DIR/build.log"
fi

if [[ ! -f "$RUN_MARKER" ]]; then
    {
        echo "stage: run"
        if [[ "$PREFLIGHT" -eq 1 ]]; then
            rm -rf "$DATASET_FOR_RUN"
            mkdir -p "$DATASET_FOR_RUN/captions"
            "$PYTHON_BIN" - "$DATASET_DIR" "$DATASET_FOR_RUN" <<'PY'
import pathlib
import sys
import pandas as pd

source = pathlib.Path(sys.argv[1])
target = pathlib.Path(sys.argv[2])
for name in ("captions.tsv", "captions_source.tsv"):
    frame = pd.read_csv(source / "captions" / name, sep="\t").iloc[:2]
    frame.to_csv(target / "captions" / name, sep="\t", index=False)
PY
            ln -s "$DATASET_DIR/latents" "$DATASET_FOR_RUN/latents"
            ln -s "$DATASET_DIR/validation" "$DATASET_FOR_RUN/validation"
        fi
        cd "$WORK_DIR/text_to_image"
        rm -rf "$WORK_DIR/text_to_image/coco2014"
        ln -s "$DATASET_FOR_RUN" coco2014
        ln -sfnT "$MODEL_DIR" model
        test -s coco2014/captions/captions.tsv
        test -s model/checkpoint_pipe/model_index.json
        rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" \
              "$OUTPUT_DIR/mlperf_log_detail.txt" \
              "$OUTPUT_DIR/mlperf_log_summary.txt" \
              "$OUTPUT_DIR/results.json"
        export TORCH_HOME="$TARGET_DIR/torch"
        export HF_HOME="$TARGET_DIR/huggingface"
        export XDG_CACHE_HOME="$TARGET_DIR/cache"
        mkdir -p "$TORCH_HOME/hub/checkpoints" "$HF_HOME" "$XDG_CACHE_HOME"
        ln -sfn \
            "$CACHE_ROOT/torch/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth" \
            "$TORCH_HOME/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth"
        "$PYTHON_BIN" -c \
            'import runpy, torch; print("torch cuda: available=%s names=%s" % (torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]), flush=True); runpy.run_path("main.py", run_name="__main__")' \
            --dataset coco-1024 \
            --dataset-path coco2014 \
            --profile stable-diffusion-xl-pytorch \
            --accuracy \
            --model-path model/ \
            --dtype fp16 \
            --device cuda \
            --scenario Offline \
            --output "$OUTPUT_DIR" \
            "${SAMPLE_ARGS[@]}"
        test -s "$OUTPUT_DIR/mlperf_log_accuracy.json"
        test -s "$OUTPUT_DIR/mlperf_log_detail.txt"
        touch "$RUN_MARKER"
    } 2>&1 | tee "$OUTPUT_DIR/run.log"
fi

if [[ ! -f "$EVAL_MARKER" ]]; then
    {
        echo "stage: evaluate"
        cd "$WORK_DIR/text_to_image"
        export TORCH_HOME="$TARGET_DIR/torch"
        export HF_HOME="$TARGET_DIR/huggingface"
        export XDG_CACHE_HOME="$TARGET_DIR/cache"
        "$PYTHON_BIN" tools/accuracy_coco.py \
            --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
            --caption-path "$CAPTION_FOR_EVAL" \
            --statistics-path "$WORK_DIR/text_to_image/tools/val2014.npz" \
            --output-file "$OUTPUT_DIR/coco-results.json" \
            --device gpu \
            | tee "$OUTPUT_DIR/accuracy.txt"
        "$PYTHON_BIN" - "$OUTPUT_DIR/accuracy.txt" <<'PY'
import ast
import math
import pathlib
import sys

lines = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
matches = [line.split("Accuracy Results: ", 1)[1] for line in lines if line.startswith("Accuracy Results: ")]
if len(matches) != 1:
    raise SystemExit(f"expected exactly one Accuracy Results line, found {len(matches)}")
result = ast.literal_eval(matches[0])
score = float(result["FID_SCORE"])
if not math.isfinite(score):
    raise SystemExit(f"FID_SCORE is not finite: {score}")
print(f"validated FID_SCORE: {result['FID_SCORE']}")
PY
        touch "$EVAL_MARKER"
    } 2>&1 | tee "$OUTPUT_DIR/evaluator.log"
fi

echo "reproduction complete: $TARGET ($OUTPUT_DIR)"
