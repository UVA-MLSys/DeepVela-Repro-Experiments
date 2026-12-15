#!/bin/bash
#SBATCH --job-name=mlperf-reproduce
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:a100:1

set -euo pipefail

if [[ $# -ne 2 || "$1" != "--target" ]]; then
    echo "usage: $0 --target <target-id>" >&2
    exit 2
fi

TARGET=$2
case "$TARGET" in
    resnet50-onnxruntime|resnet50-pytorch|resnet50-pytorch-int8|resnet50-tf|retinanet-onnxruntime|retinanet-pytorch) ;;
    *) echo "unknown target: $TARGET" >&2; exit 2 ;;
esac

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    BASE_DIR=$SLURM_SUBMIT_DIR
else
    BASE_DIR=$(cd "$(dirname "$0")" && pwd)
fi
REPO_DIR=$BASE_DIR/repo
OUTPUT_DIR=${OUTPUT_DIR:-$BASE_DIR/$TARGET/out}
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
UV_CACHE_DIR=$CACHE_ROOT/uv
UV_EXCLUDE_NEWER=2026-11-10
export UV_CACHE_DIR UV_EXCLUDE_NEWER

TARGET_DIR=$(dirname "$OUTPUT_DIR")
WORK_DIR=$TARGET_DIR/work
SRC_DIR=$WORK_DIR/repo
VENV_DIR=$WORK_DIR/venv
mkdir -p "$OUTPUT_DIR" "$WORK_DIR"
exec > >(tee "$TARGET_DIR/run.log") 2>&1

echo "target: $TARGET"
echo "output: $OUTPUT_DIR"
echo "source: $REPO_DIR"

rm -rf "$SRC_DIR"
cp -a "$REPO_DIR" "$SRC_DIR"

# Instrument the backend copy with the target-required runtime facts.
python3 - "$SRC_DIR" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "vision/classification_and_detection/python"

p = root / "backend_onnxruntime.py"
s = p.read_text()
needle = "        opt = rt.SessionOptions()\n"
s = s.replace(needle, needle + '        opt.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))\n        opt.inter_op_num_threads = 1\n')
needle = "        # get input and output names\n"
s = s.replace(needle, '        print("onnxruntime providers: {}".format(self.sess.get_providers()), flush=True)\n\n' + needle)
p.write_text(s)

p = root / "backend_pytorch_native.py"
s = p.read_text()
needle = "        self.model = self.model.to(self.device)\n"
s = s.replace(needle, needle + '        print("pytorch device: {}".format(next(self.model.parameters()).device), flush=True)\n')
p.write_text(s)

p = root / "backend_tf.py"
s = p.read_text()
needle = "    def load(self, model_path, inputs=None, outputs=None):\n"
s = s.replace(needle, needle + '        print("tensorflow gpus: {}".format(tf.config.list_physical_devices("GPU")), flush=True)\n')
p.write_text(s)

# Accuracy mode asks LoadGen for the full QSL. Keep it lazy so RetinaNet does
# not materialize ~190 GB of 800x800 float32 tensors in memory and on disk.
p = root / "dataset.py"
s = p.read_text()
s = s.replace(
'''    def load_query_samples(self, sample_list):
        self.image_list_inmemory = {}
        for sample in sample_list:
            self.image_list_inmemory[sample], _ = self.get_item(sample)
        self.last_loaded = time.time()
''',
'''    def load_query_samples(self, sample_list):
        self.image_list_inmemory = {}
        self.last_loaded = time.time()
''')
s = s.replace(
'''    def get_samples(self, id_list):
        data = np.array([self.image_list_inmemory[id] for id in id_list])
        return data, self.label_list[id_list]
''',
'''    def get_samples(self, id_list):
        data = np.array([self.get_item(id)[0] for id in id_list])
        return data, self.label_list[id_list]
''')
p.write_text(s)

for filename in ("imagenet.py", "openimages.py"):
    p = root / filename
    s = p.read_text().replace(
        'if not os.path.exists(dst + ".npy"):',
        'if False and not os.path.exists(dst + ".npy"):')
    old = '''    def get_item(self, nr):
        """Get image by number in the list."""
        dst = os.path.join(self.cache_dir, self.image_list[nr])
        img = np.load(dst + ".npy")
        return img, self.label_list[nr]
'''
    new = '''    def get_item(self, nr):
        src = os.path.join(self.data_path, self.image_list[nr])
        img_org = cv2.imread(src)
        img = self.pre_process(
            img_org, need_transpose=self.need_transpose, dims=self.image_size
        )
        return img, self.label_list[nr]
'''
    if old not in s:
        raise RuntimeError("lazy get_item patch did not match " + filename)
    p.write_text(s.replace(old, new))

p = root / "backend_tvm.py"
s = p.read_text()
old = '''            return [
                self.executor.get_output(0).asnumpy()[:batch_size],
                self.executor.get_output(1).asnumpy()[:batch_size],
            ]
'''
new = '''            return [
                self.executor.get_output(i).asnumpy()[:batch_size]
                for i in range(self.executor.get_num_outputs())
            ]
'''
if old not in s:
    raise RuntimeError("TVM output-count patch did not match")
p.write_text(s.replace(old, new))

# The documented ResNet checkpoint is a state_dict, not an ONNX model.
p = root / "backend_pytorch.py"
p.write_text('''"""PyTorch backend for the TorchVision ResNet-50 state dictionary."""\nimport torch\nimport torchvision\nimport backend\n\n\n+class BackendPytorch(backend.Backend):\n+    def __init__(self):\n+        super().__init__()\n+        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")\n+\n+    def version(self):\n+        return torch.__version__\n+\n+    def name(self):\n+        return "pytorch"\n+\n+    def image_format(self):\n+        return "NCHW"\n+\n+    def load(self, model_path, inputs=None, outputs=None):\n+        self.model = torchvision.models.resnet50(weights=None)\n+        state = torch.load(model_path, map_location="cpu", weights_only=False)\n+        self.model.load_state_dict(state)\n+        self.model.eval().to(self.device)\n+        self.inputs = inputs or ["image"]\n+        self.outputs = outputs or ["output"]\n+        print("pytorch device: {}".format(next(self.model.parameters()).device), flush=True)\n+        return self\n+\n+    def predict(self, feed):\n+        data = torch.as_tensor(next(iter(feed.values())), device=self.device)\n+        with torch.inference_mode():\n+            return [self.model(data).cpu().numpy()]\n+'''.replace("\n+", "\n"))
PY

PYTHON_BIN=${PYTHON_BIN:-python3.10}
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    uv venv --python "$PYTHON_BIN" "$VENV_DIR" 2>&1 | tee "$TARGET_DIR/build.log"
else
    : > "$TARGET_DIR/build.log"
fi

COMMON_PKGS=("numpy<2" "opencv-python-headless<5" pillow pycocotools "mlcommons-loadgen==6.0.17")
case "$TARGET" in
    resnet50-onnxruntime|retinanet-onnxruntime)
        BACKEND_PKGS=(onnxruntime-gpu "nvidia-cublas-cu12==12.1.3.1" "nvidia-cuda-runtime-cu12==12.1.105" "nvidia-cudnn-cu12==9.1.0.70" "nvidia-cufft-cu12==11.0.2.54")
        ;;
    resnet50-pytorch|retinanet-pytorch)
        BACKEND_PKGS=("torch==2.4.1" "torchvision==0.19.1")
        ;;
    resnet50-pytorch-int8)
        BACKEND_PKGS=(attrs cloudpickle decorator psutil scipy "synr==0.6.0" tornado typing-extensions "torch==2.4.1" "torchvision==0.19.1")
        ;;
    resnet50-tf)
        BACKEND_PKGS=("tensorflow[and-cuda]==2.15.1" "grpcio==1.84.1")
        ;;
esac
uv pip install --offline --python "$VENV_DIR/bin/python" "${COMMON_PKGS[@]}" "${BACKEND_PKGS[@]}" 2>&1 | tee -a "$TARGET_DIR/build.log"

if [[ "$TARGET" == resnet50-pytorch-int8 ]]; then
    # The cached model-tvm.so was built by TVM 0.10. Use the matching cached
    # wheel payload rather than a newer, ABI-incompatible PyPI runtime.
    TVM_PAYLOAD=$UV_CACHE_DIR/archive-v0/C8n6fJsmci7MvtSz
    SITE_PACKAGES=$VENV_DIR/lib/python3.10/site-packages
    cp -a "$TVM_PAYLOAD/tvm" "$TVM_PAYLOAD/apache_tvm.libs" \
        "$TVM_PAYLOAD/apache_tvm-0.10.0.dist-info" "$SITE_PACKAGES/"
fi

export PATH="$VENV_DIR/bin:$PATH"
export PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$WORK_DIR/xdg-cache"
export TORCH_HOME="$WORK_DIR/torch-cache"
mkdir -p "$XDG_CACHE_HOME" "$TORCH_HOME"
NVIDIA_ROOT=$VENV_DIR/lib/python3.10/site-packages/nvidia
export LD_LIBRARY_PATH="$NVIDIA_ROOT/cublas/lib:$NVIDIA_ROOT/cuda_runtime/lib:$NVIDIA_ROOT/cudnn/lib:$NVIDIA_ROOT/cufft/lib:${LD_LIBRARY_PATH:-}"
export TF_INTRA_OP_PARALLELISM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export TF_INTER_OP_PARALLELISM_THREADS=1

APP_DIR=$SRC_DIR/vision/classification_and_detection
IMAGENET_DIR=$CACHE_ROOT/resnet50-pytorch/imagenet_val/imagenet2012
OPENIMAGES_DIR=$CACHE_ROOT/classification-and-detection/openimages
RUN_ARGS=(--accuracy --scenario Offline --threads "${SLURM_CPUS_PER_TASK:-16}")
if [[ -n "${REPRODUCE_SMOKE_COUNT:-}" ]]; then
    RUN_ARGS+=(--count "$REPRODUCE_SMOKE_COUNT")
fi

case "$TARGET" in
    resnet50-onnxruntime)
        BACKEND=onnxruntime; MODEL=resnet50; DEVICE=gpu
        DATA_DIR=$IMAGENET_DIR; MODEL_DIR=$CACHE_ROOT/resnet50-onnxruntime/model
        ;;
    resnet50-pytorch)
        BACKEND=pytorch; MODEL=resnet50; DEVICE=gpu
        DATA_DIR=$IMAGENET_DIR; MODEL_DIR=$CACHE_ROOT/resnet50-pytorch/model
        ;;
    resnet50-pytorch-int8)
        BACKEND=tvm-pytorch; MODEL=resnet50; DEVICE=cpu
        DATA_DIR=$IMAGENET_DIR; MODEL_DIR=$CACHE_ROOT/classification-and-detection/resnet50-pytorch-int8/model
        RUN_ARGS+=(--max-batchsize 32 --threads "${REPRODUCE_TVM_THREADS:-1}")
        ;;
    resnet50-tf)
        BACKEND=tf; MODEL=resnet50; DEVICE=gpu
        DATA_DIR=$IMAGENET_DIR; MODEL_DIR=$CACHE_ROOT/classification-and-detection/resnet50-tf/model
        ;;
    retinanet-onnxruntime)
        BACKEND=onnxruntime; MODEL=retinanet; DEVICE=gpu
        DATA_DIR=$OPENIMAGES_DIR/validation/data; MODEL_DIR=$CACHE_ROOT/classification-and-detection/retinanet/model
        RUN_ARGS+=(--dataset-list "$OPENIMAGES_DIR/annotations/openimages-mlperf.json" --max-batchsize 1)
        ;;
    retinanet-pytorch)
        BACKEND=pytorch; MODEL=retinanet; DEVICE=gpu
        DATA_DIR=$OPENIMAGES_DIR/validation/data; MODEL_DIR=$CACHE_ROOT/classification-and-detection/retinanet/model
        RUN_ARGS+=(--dataset-list "$OPENIMAGES_DIR/annotations/openimages-mlperf.json")
        ;;
esac
export DATA_DIR MODEL_DIR OUTPUT_DIR

cd "$APP_DIR"
./run_local.sh "$BACKEND" "$MODEL" "$DEVICE" "${RUN_ARGS[@]}" 2>&1 | tee "$TARGET_DIR/inference.log"

if [[ "$MODEL" == resnet50 ]]; then
    python tools/accuracy-imagenet.py \
        --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
        --imagenet-val-file "$IMAGENET_DIR/val_map.txt" \
        2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$TARGET_DIR/evaluator.log"
else
    python tools/accuracy-openimages.py \
        --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
        --openimages-dir "$OPENIMAGES_DIR" \
        --output-file "$OUTPUT_DIR/openimages-results.json" \
        2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$TARGET_DIR/evaluator.log"
fi

test -s "$OUTPUT_DIR/mlperf_log_accuracy.json"
test -s "$OUTPUT_DIR/mlperf_log_detail.txt"
test -s "$OUTPUT_DIR/accuracy.txt"
