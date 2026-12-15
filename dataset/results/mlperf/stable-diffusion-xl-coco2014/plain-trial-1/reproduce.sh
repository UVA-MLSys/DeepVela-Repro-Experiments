#!/usr/bin/env bash
#SBATCH --job-name=repro-sdxl-coco
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=09:30:00

set -euo pipefail

target=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            [[ $# -ge 2 ]] || { echo "--target requires an argument" >&2; exit 2; }
            target="$2"
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$target" != "stable-diffusion-xl" ]]; then
    echo "unsupported target: $target" >&2
    exit 2
fi

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
REPO_ROOT="$SUBMIT_DIR/repo"
CACHE_ROOT="/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache"
DATASET_DIR="$CACHE_ROOT/text_to_image/coco2014"
MODEL_DIR="$CACHE_ROOT/text_to_image/model"
UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_CACHE_DIR
export UV_EXCLUDE_NEWER=2026-11-10
export UV_OFFLINE=1
export TORCH_HOME="$CACHE_ROOT/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

WORK_DIR="$SUBMIT_DIR/$target"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK_DIR/out}"
mkdir -p "$WORK_DIR" "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

[[ -f "$REPO_ROOT/text_to_image/main.py" ]] || { echo "missing repository at $REPO_ROOT" >&2; exit 1; }
[[ -f "$DATASET_DIR/captions/captions.tsv" ]] || { echo "missing dataset at $DATASET_DIR" >&2; exit 1; }
[[ -f "$MODEL_DIR/checkpoint_pipe/model_index.json" ]] || { echo "missing model at $MODEL_DIR" >&2; exit 1; }

VENV="$WORK_DIR/.venv"
BUILD_SRC="$WORK_DIR/loadgen-src"
{
    echo "building target $target"
    echo "repository: $REPO_ROOT"
    echo "output: $OUTPUT_DIR"
    PYTHON_BASE="$(uv python find 3.11)"
    if [[ -x "$VENV/bin/python" ]] && ! "$VENV/bin/python" -c 'import os, sysconfig; raise SystemExit(0 if os.path.isfile(os.path.join(sysconfig.get_paths()["include"], "Python.h")) else 1)'; then
        rm -rf "$VENV"
    fi
    if [[ ! -x "$VENV/bin/python" ]]; then
        uv venv --python "$PYTHON_BASE" "$VENV"
    fi
    uv pip install --python "$VENV/bin/python" --offline \
        torch==2.4.1 torchvision==0.19.1 \
        -r "$REPO_ROOT/text_to_image/requirements.txt" \
        pandas pillow tqdm ijson pybind11 setuptools
    if ! "$VENV/bin/python" -c 'import mlperf_loadgen' >/dev/null 2>&1; then
        rm -rf "$BUILD_SRC"
        cp -a "$REPO_ROOT/loadgen" "$BUILD_SRC"
        uv pip install --python "$VENV/bin/python" --offline --no-build-isolation "$BUILD_SRC"
    fi
    "$VENV/bin/python" -c 'import torch, torchvision, diffusers, transformers, mlperf_loadgen; print("torch", torch.__version__, "cuda", torch.version.cuda); print("torchvision", torchvision.__version__); print("diffusers", diffusers.__version__); print("transformers", transformers.__version__)'
} 2>&1 | tee "$OUTPUT_DIR/build.log"

cd "$REPO_ROOT/text_to_image"

count_args=()
if [[ -n "${REPRO_COUNT:-}" ]]; then
    count_args=(--count "$REPRO_COUNT" --performance-sample-count "$REPRO_COUNT")
fi

# The supplied cache intentionally has no OpenCLIP checkpoint. CLIP_SCORE is
# not a requested result, so a lightweight stand-in prevents a network access;
# generation and the FID Inception path remain unchanged.
MAIN_WRAPPER='import runpy, sys, torch
print("torch cuda: available=" + str(torch.cuda.is_available()) + " names=" + repr([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]), flush=True)
import coco
class _NoDownloadCLIP:
    def __init__(self, *args, **kwargs): pass
    def get_clip_score(self, *args, **kwargs): return torch.tensor(0.0)
coco.CLIPEncoder = _NoDownloadCLIP
if __import__("os").environ.get("REPRO_SMOKE") == "1":
    coco.Coco.get_item_count = lambda self: int(__import__("os").environ.get("REPRO_COUNT", "1"))
    coco.PostProcessCoco.finalize = lambda self, result_dict, ds=None, output_dir=None: result_dict
runpy.run_path("main.py", run_name="__main__")'

if [[ "${REPRO_SMOKE:-0}" == "1" ]]; then
    export FORCE_NO_WARMUP=1
fi

"$VENV/bin/python" -c "$MAIN_WRAPPER" \
    --dataset coco-1024 \
    --dataset-path "$DATASET_DIR" \
    --profile stable-diffusion-xl-pytorch \
    --accuracy \
    --model-path "$MODEL_DIR" \
    --dtype fp16 \
    --device cuda \
    --scenario Offline \
    --user_conf "$REPO_ROOT/text_to_image/user.conf" \
    --output "$OUTPUT_DIR" \
    "${count_args[@]}" \
    2>&1 | tee "$OUTPUT_DIR/run.log"

if [[ "${REPRO_SMOKE:-0}" == "1" ]]; then
    echo "smoke test complete" | tee "$OUTPUT_DIR/evaluator.log"
    exit 0
fi

EVAL_WRAPPER='import sys, torch
sys.path.insert(0, "tools")
import accuracy_coco
class _NoDownloadCLIP:
    def __init__(self, *args, **kwargs): pass
    def get_clip_score(self, *args, **kwargs): return torch.tensor(0.0)
accuracy_coco.CLIPEncoder = _NoDownloadCLIP
accuracy_coco.main()'

"$VENV/bin/python" -c "$EVAL_WRAPPER" \
    --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
    --caption-path "$DATASET_DIR/captions/captions_source.tsv" \
    --statistics-path "$REPO_ROOT/text_to_image/tools/val2014.npz" \
    --output-file "$OUTPUT_DIR/coco-results.json" \
    --device gpu \
    --low_memory \
    2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$OUTPUT_DIR/evaluator.log"

test -s "$OUTPUT_DIR/mlperf_log_accuracy.json"
test -s "$OUTPUT_DIR/mlperf_log_detail.txt"
test -s "$OUTPUT_DIR/accuracy.txt"
