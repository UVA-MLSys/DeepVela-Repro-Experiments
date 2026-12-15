#!/bin/bash
#SBATCH --job-name=mlperf-cd-reproduce
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb

set -euo pipefail

CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export UV_OFFLINE=1
export UV_LINK_MODE=copy

ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
REPO="$ROOT/repo"
APP="$REPO/vision/classification_and_detection"
IMAGENET_DIR="$CACHE_ROOT/resnet50-pytorch/imagenet_val/imagenet2012"
OPENIMAGES_DIR="$CACHE_ROOT/classification-and-detection/openimages"

TARGET=
STAGE=all
COUNT=
BENCH_EXTRA=
FROM=
BENCH_THREADS=${SLURM_CPUS_PER_TASK:-16}
while [ "$#" -gt 0 ]; do
    case "$1" in
        --target) TARGET=${2:?missing target}; shift 2 ;;
        --stage) STAGE=${2:?missing stage}; shift 2 ;;
        --count) COUNT=${2:?missing count}; shift 2 ;;
        --from) FROM=${2:?missing stage}; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "$TARGET" in
    resnet50-onnxruntime)
        BACKEND=onnxruntime; MODEL=resnet50; DEVICE=gpu
        MODEL_DIR="$CACHE_ROOT/resnet50-onnxruntime/model"; MODEL_FILE=resnet50_v1.onnx
        DATA_DIR="$IMAGENET_DIR"; KIND=imagenet; EXTRA_PACKAGES=(onnxruntime-gpu==1.19.2 nvidia-cublas-cu12==12.1.3.1 nvidia-cuda-runtime-cu12==12.1.105 nvidia-cudnn-cu12==9.1.0.70 nvidia-cufft-cu12==11.0.2.54)
        ;;
    resnet50-pytorch)
        BACKEND=pytorch; MODEL=resnet50; DEVICE=gpu
        MODEL_DIR="$CACHE_ROOT/resnet50-pytorch/model"; MODEL_FILE=resnet50-19c8e357.pth
        DATA_DIR="$IMAGENET_DIR"; KIND=imagenet; EXTRA_PACKAGES=(torch==2.4.1 torchvision==0.19.1)
        BENCH_EXTRA="--backend pytorch-native"
        ;;
    resnet50-pytorch-int8)
        BACKEND=tvm-pytorch; MODEL=resnet50; DEVICE=cpu
        MODEL_DIR="$CACHE_ROOT/classification-and-detection/resnet50-pytorch-int8/model"; MODEL_FILE=resnet50_INT8bit_quantized.pt
        DATA_DIR="$IMAGENET_DIR"; KIND=imagenet; EXTRA_PACKAGES=(torch==2.4.1 torchvision==0.19.1)
        BENCH_EXTRA="--backend pytorch-native"
        ;;
    resnet50-tf)
        BACKEND=tf; MODEL=resnet50; DEVICE=gpu
        MODEL_DIR="$CACHE_ROOT/classification-and-detection/resnet50-tf/model"; MODEL_FILE=resnet50_v1.pb
        DATA_DIR="$IMAGENET_DIR"; KIND=imagenet; EXTRA_PACKAGES=('tensorflow[and-cuda]==2.15.1')
        ;;
    retinanet-onnxruntime)
        BACKEND=onnxruntime; MODEL=retinanet; DEVICE=gpu
        MODEL_DIR="$CACHE_ROOT/classification-and-detection/retinanet/model"; MODEL_FILE=resnext50_32x4d_fpn.onnx
        DATA_DIR="$OPENIMAGES_DIR/validation/data"; KIND=openimages; EXTRA_PACKAGES=(onnxruntime-gpu==1.19.2 nvidia-cublas-cu12==12.1.3.1 nvidia-cuda-runtime-cu12==12.1.105 nvidia-cudnn-cu12==9.1.0.70 nvidia-cufft-cu12==11.0.2.54)
        BENCH_EXTRA="--dataset-list $OPENIMAGES_DIR/annotations/openimages-mlperf.json --preprocessed_dir $ROOT/.retinanet-preprocessed"
        BENCH_THREADS=1
        ;;
    retinanet-pytorch)
        BACKEND=pytorch; MODEL=retinanet; DEVICE=gpu
        MODEL_DIR="$CACHE_ROOT/classification-and-detection/retinanet/model"; MODEL_FILE=resnext50_32x4d_fpn.pth
        DATA_DIR="$OPENIMAGES_DIR/validation/data"; KIND=openimages; EXTRA_PACKAGES=(torch==2.4.1 torchvision==0.19.1)
        BENCH_EXTRA="--dataset-list $OPENIMAGES_DIR/annotations/openimages-mlperf.json --preprocessed_dir $ROOT/.retinanet-preprocessed"
        ;;
    *) echo "missing or unsupported --target: $TARGET" >&2; exit 2 ;;
esac

WORK="$ROOT/$TARGET"
FINAL_OUTPUT=${OUTPUT_DIR:-$WORK/out}
VENV="$WORK/.venv"
mkdir -p "$WORK" "$FINAL_OUTPUT"

clear_final_outputs() {
    rm -f "$FINAL_OUTPUT/mlperf_log_accuracy.json" \
        "$FINAL_OUTPUT/mlperf_log_detail.txt" \
        "$FINAL_OUTPUT/mlperf_log_summary.txt" \
        "$FINAL_OUTPUT/mlperf_log_trace.json" \
        "$FINAL_OUTPUT/accuracy.txt" \
        "$FINAL_OUTPUT/openimages-results.json" \
        "$FINAL_OUTPUT/results.json"
}

case "$FROM" in
    "") ;;
    build)
        rm -rf "$VENV"
        rm -f "$WORK/build.ok" "$WORK/preflight.ok" "$WORK/run.ok"
        clear_final_outputs
        ;;
    preflight) rm -f "$WORK/preflight.ok" "$WORK/run.ok" ;;
    run) rm -f "$WORK/run.ok"; clear_final_outputs ;;
    *) echo "unsupported --from stage: $FROM" >&2; exit 2 ;;
esac

validate_inputs() {
    test -f "$MODEL_DIR/$MODEL_FILE"
    if [ "$KIND" = imagenet ]; then
        test "$(wc -l < "$IMAGENET_DIR/val_map.txt")" -eq 50000
        test "$(find "$IMAGENET_DIR" -maxdepth 1 -type f -name '*.JPEG' | wc -l)" -eq 50000
    else
        test -f "$OPENIMAGES_DIR/annotations/openimages-mlperf.json"
        test "$(find "$OPENIMAGES_DIR/validation/data" -maxdepth 1 -type f | wc -l)" -eq 24781
    fi
    if [ "$TARGET" = resnet50-pytorch-int8 ]; then
        test -f "$MODEL_DIR/model-tvm.so"
        test -f "$MODEL_DIR/input_layer_name"
    fi
}

build_env() {
    if [ -f "$WORK/build.ok" ]; then return; fi
    exec > >(tee -a "$WORK/build.log") 2>&1
    echo "building environment for $TARGET"
    validate_inputs
    uv venv --python /usr/bin/python3.11 "$VENV"
    uv pip install --python "$VENV/bin/python" \
        numpy==1.26.4 opencv-python-headless==4.11.0.86 pycocotools==2.0.7 \
        mlcommons-loadgen==5.1.1 pillow==10.4.0 "${EXTRA_PACKAGES[@]}"
    "$VENV/bin/python" -c 'import cv2, mlperf_loadgen, numpy, pycocotools'
    touch "$WORK/build.ok"
}

diagnostic() {
    case "$TARGET" in
        *onnxruntime)
            "$VENV/bin/python" - "$MODEL_DIR/$MODEL_FILE" <<'PY'
import onnxruntime as ort, sys
s = ort.InferenceSession(sys.argv[1], providers=["CUDAExecutionProvider"])
print("onnxruntime providers: " + repr(s.get_providers()), flush=True)
assert s.get_providers()[0] == "CUDAExecutionProvider"
PY
            ;;
        resnet50-pytorch|retinanet-pytorch)
            PYTHONPATH="$APP/python" "$VENV/bin/python" - "$MODEL_DIR/$MODEL_FILE" <<'PY'
import sys, torch, torchvision
m = torch.load(sys.argv[1], weights_only=False)
if isinstance(m, dict):
    n = torchvision.models.resnet50(weights=None)
    n.load_state_dict(m)
    m = n
m = m.eval().to("cuda:0")
print("pytorch device: " + str(next(m.parameters()).device), flush=True)
assert next(m.parameters()).device.type == "cuda"
PY
            ;;
        resnet50-tf)
            "$VENV/bin/python" - <<'PY'
import tensorflow as tf
g = tf.config.list_physical_devices('GPU')
print("tensorflow gpus: " + repr(g), flush=True)
assert g
PY
            ;;
    esac
}

prepare_source() {
    # TVM 0.26 removed this unused compatibility import.
    if grep -q '^from tvm import auto_scheduler$' "$APP/python/backend_tvm.py"; then
        sed -i '/^from tvm import auto_scheduler$/d' "$APP/python/backend_tvm.py"
    fi
    if ! grep -q 'return \[output.cpu().numpy()\]' "$APP/python/backend_pytorch_native.py"; then
        sed -i '/        return output/i\        if isinstance(output, torch.Tensor):\n            return [output.cpu().numpy()]' \
            "$APP/python/backend_pytorch_native.py"
    fi
    if ! grep -q 'loaded = torch.load' "$APP/python/backend_pytorch_native.py"; then
        sed -i 's/        self.model = torch.load(model_path, weights_only=False)/        loaded = torch.load(model_path, weights_only=False)\n        if isinstance(loaded, dict):\n            self.model = torchvision.models.resnet50(weights=None)\n            self.model.load_state_dict(loaded)\n        else:\n            self.model = loaded/' "$APP/python/backend_pytorch_native.py"
    fi
    if ! grep -q 'parameter = next(self.model.parameters(), None)' "$APP/python/backend_pytorch_native.py"; then
        sed -i '/        self.model = self.model.to(self.device)/a\        parameter = next(self.model.parameters(), None)\n        if parameter is not None:\n            print("pytorch device: " + str(parameter.device), flush=True)' "$APP/python/backend_pytorch_native.py"
    fi
}

evaluate() {
    local output=$1 log=$2
    if [ "$KIND" = imagenet ]; then
        "$VENV/bin/python" tools/accuracy-imagenet.py \
            --mlperf-accuracy-file "$output/mlperf_log_accuracy.json" \
            --imagenet-val-file "$IMAGENET_DIR/val_map.txt" | tee "$output/accuracy.txt" "$log"
    else
        "$VENV/bin/python" tools/accuracy-openimages.py \
            --mlperf-accuracy-file "$output/mlperf_log_accuracy.json" \
            --openimages-dir "$OPENIMAGES_DIR" \
            --output-file "$output/openimages-results.json" | tee "$output/accuracy.txt" "$log"
    fi
}

run_benchmark() {
    local output=$1 count_arg=$2 run_log=$3 eval_log=$4
    mkdir -p "$output"
    export PATH="$VENV/bin:$PATH"
    if [ -d "$VENV/lib/python3.11/site-packages/nvidia" ]; then
        NVIDIA_LIBS=$(find "$VENV/lib/python3.11/site-packages/nvidia" -type d -name lib | paste -sd: -)
        export LD_LIBRARY_PATH="$NVIDIA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    prepare_source
    export MODEL_DIR DATA_DIR OUTPUT_DIR="$output"
    export EXTRA_OPS="$BENCH_EXTRA"
    if [ "$DEVICE" = cpu ]; then
        export CUDA_VISIBLE_DEVICES=""
    else
        unset CUDA_VISIBLE_DEVICES || true
    fi
    export USE_GPU=yes
    export TF_FORCE_GPU_ALLOW_GROWTH=true
    export TF_INTRA_OP_PARALLELISM_THREADS=${SLURM_CPUS_PER_TASK:-16}
    export TF_INTER_OP_PARALLELISM_THREADS=2
    cd "$APP"
    diagnostic 2>&1 | tee -a "$run_log"
    set +e
    ./run_local.sh "$BACKEND" "$MODEL" "$DEVICE" --accuracy --scenario Offline \
        --threads "$BENCH_THREADS" $count_arg 2>&1 | tee -a "$run_log"
    rc=${PIPESTATUS[0]}
    set -e
    [ "$rc" -eq 0 ]
    test -s "$output/mlperf_log_accuracy.json"
    test -s "$output/mlperf_log_detail.txt"
    evaluate "$output" "$eval_log"
}

preflight() {
    local n=${COUNT:-4}
    local p="$WORK/preflight-out"
    run_benchmark "$p" "--count $n" "$WORK/preflight-run.log" "$WORK/preflight-evaluator.log"
    touch "$WORK/preflight.ok"
}

full_run() {
    run_benchmark "$FINAL_OUTPUT" "" "$WORK/run.log" "$WORK/evaluator.log"
    touch "$WORK/run.ok"
}

case "$STAGE" in
    build) build_env ;;
    preflight) build_env; preflight ;;
    run) build_env; full_run ;;
    all) build_env; full_run ;;
    *) echo "unsupported --stage: $STAGE" >&2; exit 2 ;;
esac
