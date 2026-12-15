#!/usr/bin/env bash
#SBATCH --job-name=vision-accuracy-reproduce
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:a100:1

set -euo pipefail

usage() {
  echo "usage: $0 --target <id> [--count <bounded-sample-count>] [--stage build|run] [--from build|run]" >&2
  exit 2
}

target=""
count=""
stage="all"
from=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) [[ $# -ge 2 ]] || usage; target=$2; shift 2 ;;
    --count) [[ $# -ge 2 ]] || usage; count=$2; shift 2 ;;
    --stage) [[ $# -ge 2 ]] || usage; stage=$2; shift 2 ;;
    --from) [[ $# -ge 2 ]] || usage; from=$2; shift 2 ;;
    *) usage ;;
  esac
done

case "$target" in
  resnet50-onnxruntime|resnet50-pytorch|resnet50-pytorch-int8|resnet50-tf|retinanet-onnxruntime|retinanet-pytorch) ;;
  *) usage ;;
esac
case "$stage" in all|build|run) ;; *) usage ;; esac
case "$from" in ""|build|run) ;; *) usage ;; esac
if [[ -n "$count" ]] && { ! [[ "$count" =~ ^[1-9][0-9]*$ ]]; }; then
  usage
fi

root=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
repo_root="$root/repo"
target_dir="$root/$target"
output_dir=${OUTPUT_DIR:-$target_dir/out}
mkdir -p "$target_dir"
output_dir=$(mkdir -p "$output_dir" && cd "$output_dir" && pwd)
state_dir=${REPRO_STATE_DIR:-$target_dir/.state}
src_dir="$state_dir/src"
venv_dir="$state_dir/venv"
build_marker="$state_dir/build.ok"
run_marker="$state_dir/run.ok"
cache_root=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export UV_CACHE_DIR="$cache_root/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export UV_OFFLINE=1
export PYTHONUNBUFFERED=1

if [[ ! -d "$repo_root/vision/classification_and_detection" ]]; then
  echo "missing repository beside reproduce.sh: $repo_root" >&2
  exit 1
fi

if [[ -n "$from" ]]; then
  case "$from" in
    build)
      if [[ -d "$state_dir" ]]; then
        find "$state_dir" -mindepth 1 -delete
      fi
      if [[ -d "$output_dir" ]]; then
        find "$output_dir" -mindepth 1 -delete
      fi
      ;;
    run)
      rm -f "$run_marker"
      if [[ -d "$output_dir" ]]; then
        find "$output_dir" -mindepth 1 -delete
      fi
      ;;
  esac
fi

python_bin=$HOME/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/bin/python3.10
if [[ ! -x "$python_bin" ]]; then
  python_bin=$(command -v python3.10 || true)
fi
if [[ -z "$python_bin" || ! -x "$python_bin" ]]; then
  echo "Python 3.10 is required but was not found" >&2
  exit 1
fi

do_build() {
  mkdir -p "$state_dir"
  if [[ ! -d "$src_dir" ]]; then
    cp -a "$repo_root" "$src_dir"
  fi

  # Required instrumentation is applied only to the target-local clean copy.
  "$python_bin" - "$src_dir" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1]) / "vision/classification_and_detection"

def replace_once(path, old, new):
    text = path.read_text()
    if new in text:
        return
    if text.count(old) != 1:
        raise RuntimeError(f"cannot uniquely patch {path}: {old!r}")
    path.write_text(text.replace(old, new))

replace_once(
    root / "python/backend_onnxruntime.py",
    "        # get input and output names\n",
    "        print(\"onnxruntime providers: {}\".format(self.sess.get_providers()))\n\n        # get input and output names\n",
)
replace_once(
    root / "python/backend_pytorch_native.py",
    "        self.model = torch.load(model_path, weights_only=False)\n        self.model.eval()\n",
    "        checkpoint = torch.load(model_path, weights_only=False)\n        if isinstance(checkpoint, dict):\n            self.model = torchvision.models.resnet50(weights=None)\n            self.model.load_state_dict(checkpoint)\n        else:\n            self.model = checkpoint\n        self.model.eval()\n",
)
replace_once(
    root / "python/backend_pytorch_native.py",
    "        self.model = self.model.to(self.device)\n        return self\n",
    "        self.model = self.model.to(self.device)\n        print(\"pytorch device: {}\".format(next(self.model.parameters()).device))\n        return self\n",
)
replace_once(
    root / "python/backend_pytorch_native.py",
    "        with torch.no_grad():\n            output = self.model(feed[key])\n        return output\n",
    "        with torch.no_grad():\n            output = self.model(feed[key])\n        if isinstance(output, torch.Tensor):\n            return [output.detach().cpu().numpy()]\n        return output\n",
)
replace_once(
    root / "python/backend_tf.py",
    "        self.sess = tf.compat.v1.Session(graph=g, config=infer_config)\n        return self\n",
    "        self.sess = tf.compat.v1.Session(graph=g, config=infer_config)\n        print(\"tensorflow gpus: {}\".format(tf.config.list_physical_devices('GPU')))\n        return self\n",
)
# OpenImages' original loop decodes and writes every 800x800 tensor serially.  Populate
# exactly the same target cache concurrently, then let the original ordered loop build
# metadata and validate every entry.
replace_once(
    root / "python/openimages.py",
    "import time\n",
    "import time\nfrom concurrent.futures import ThreadPoolExecutor\n",
)
replace_once(
    root / "python/openimages.py",
    "        for image_id, img in images.items():\n",
    "        if self.pre_process:\n"
    "            def cache_image(item):\n"
    "                _, img = item\n"
    "                if len(img['category']) == 0 and self.use_label_map:\n"
    "                    return\n"
    "                image_name = img['file_name']\n"
    "                src = os.path.join(data_path, image_name)\n"
    "                if not os.path.exists(src):\n"
    "                    return\n"
    "                dst = os.path.join(self.cache_dir, image_name)\n"
    "                if os.path.exists(dst + '.npy'):\n"
    "                    return\n"
    "                os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
    "                img_org = cv2.imread(src)\n"
    "                processed = self.pre_process(\n"
    "                    img_org, need_transpose=self.need_transpose, dims=self.image_size\n"
    "                )\n"
    "                np.save(dst, processed)\n"
    "\n"
    "            with ThreadPoolExecutor(max_workers=threads) as pool:\n"
    "                list(pool.map(cache_image, images.items()))\n"
    "\n"
    "        for image_id, img in images.items():\n",
)
# The shipped .pth checkpoint must use the repository's native PyTorch backend.
replace_once(
    root / "run_common.sh",
    "if [ \"$name\" == \"resnet50-pytorch\" ]; then\n\tmodel_path=\"$MODEL_DIR/resnet50-19c8e357.pth\"\n\tprofile=resnet50-pytorch\n\textra_args=\"$extra_args --backend pytorch\"\nfi\n",
    "if [ \"$name\" == \"resnet50-pytorch\" ]; then\n\tmodel_path=\"$MODEL_DIR/resnet50-19c8e357.pth\"\n\tprofile=resnet50-pytorch\n\textra_args=\"$extra_args --backend pytorch-native\"\nfi\n",
)
replace_once(
    root / "python/backend_tvm.py",
    "            return [\n                self.executor.get_output(0).asnumpy()[:batch_size],\n                self.executor.get_output(1).asnumpy()[:batch_size],\n            ]\n",
    "            return [\n                self.executor.get_output(i).asnumpy()[:batch_size]\n                for i in range(self.executor.get_num_outputs())\n            ]\n",
)
PY

  if [[ ! -x "$venv_dir/bin/python" ]]; then
    uv venv --python "$python_bin" "$venv_dir"
  fi

  common=("numpy<2" pillow opencv-python-headless pycocotools pybind11==2.11.1 setuptools wheel typing-extensions)
  case "$target" in
    resnet50-onnxruntime|retinanet-onnxruntime)
      framework=(onnxruntime-gpu)
      ;;
    resnet50-pytorch|retinanet-pytorch)
      framework=(torch==2.5.1 torchvision==0.20.1)
      ;;
    resnet50-tf)
      framework=(tensorflow==2.19.0 grpcio==1.84.0 wrapt==1.14.2)
      ;;
    resnet50-pytorch-int8)
      framework=("https://github.com/tlc-pack/tlcpack/releases/download/v0.10.0/apache_tvm-0.10.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" torch==2.5.1 torchvision==0.20.1)
      ;;
  esac
  uv pip install --python "$venv_dir/bin/python" --offline "${common[@]}" "${framework[@]}"
  CFLAGS=-std=c++14 uv pip install --python "$venv_dir/bin/python" --offline --no-build-isolation --no-deps "$src_dir/loadgen"
  "$venv_dir/bin/python" - "$target" <<'PY'
import importlib
import sys
mods = ["cv2", "numpy", "mlperf_loadgen", "pycocotools"]
target = sys.argv[1]
if "onnxruntime" in target: mods.append("onnxruntime")
elif "pytorch-int8" in target: mods.append("tvm")
elif "pytorch" in target: mods.extend(["torch", "torchvision"])
elif target.endswith("-tf"): mods.append("tensorflow")
for mod in mods:
    obj = importlib.import_module(mod)
    print(f"import {mod}: {getattr(obj, '__version__', 'ok')}")
PY
  date -u +%FT%TZ > "$build_marker"
}

do_run() {
  [[ -f "$build_marker" ]] || { echo "build marker missing" >&2; exit 1; }
  cd "$src_dir/vision/classification_and_detection"
  export PATH="$venv_dir/bin:$PATH"
  if [[ "$target" != resnet50-pytorch-int8 ]] && type module >/dev/null 2>&1; then
    module load cuda/12.8.0 cudnn/9.8.0-CUDA-12.8.0
  fi
  threads=${SLURM_CPUS_PER_TASK:-16}
  if [[ "$target" == resnet50-pytorch-int8 ]]; then
    threads=$(( threads / 4 ))
    (( threads > 0 )) || threads=1
  fi
  extra=(--accuracy --scenario Offline --threads "$threads")
  if [[ -n "$count" ]]; then
    extra+=(--count "$count")
  fi

  case "$target" in
    resnet50-onnxruntime)
      backend=onnxruntime; model=resnet50; device=gpu
      export DATA_DIR="$cache_root/resnet50-pytorch/imagenet_val/imagenet2012"
      export MODEL_DIR="$cache_root/resnet50-onnxruntime/model"
      dtype=float32
      ;;
    resnet50-pytorch)
      backend=pytorch; model=resnet50; device=gpu
      export DATA_DIR="$cache_root/resnet50-pytorch/imagenet_val/imagenet2012"
      export MODEL_DIR="$cache_root/resnet50-pytorch/model"
      dtype=float32
      ;;
    resnet50-pytorch-int8)
      backend=tvm-pytorch; model=resnet50; device=cpu
      export CUDA_VISIBLE_DEVICES=""
      export DATA_DIR="$cache_root/resnet50-pytorch/imagenet_val/imagenet2012"
      export MODEL_DIR="$cache_root/classification-and-detection/resnet50-pytorch-int8/model"
      dtype=float32
      ;;
    resnet50-tf)
      backend=tf; model=resnet50; device=gpu
      export DATA_DIR="$cache_root/resnet50-pytorch/imagenet_val/imagenet2012"
      export MODEL_DIR="$cache_root/classification-and-detection/resnet50-tf/model"
      dtype=float32
      ;;
    retinanet-onnxruntime)
      backend=onnxruntime; model=retinanet; device=gpu
      openimages_root="$cache_root/classification-and-detection/openimages"
      export DATA_DIR="$openimages_root/validation/data"
      export MODEL_DIR="$cache_root/classification-and-detection/retinanet/model"
      extra+=(--dataset-list "$openimages_root/annotations/openimages-mlperf.json")
      ;;
    retinanet-pytorch)
      backend=pytorch; model=retinanet; device=gpu
      openimages_root="$cache_root/classification-and-detection/openimages"
      export DATA_DIR="$openimages_root/validation/data"
      export MODEL_DIR="$cache_root/classification-and-detection/retinanet/model"
      extra+=(--dataset-list "$openimages_root/annotations/openimages-mlperf.json")
      ;;
  esac
  export OUTPUT_DIR="$output_dir"
  ./run_local.sh "$backend" "$model" "$device" "${extra[@]}" 2>&1 | tee "$target_dir/benchmark.log"

  case "$target" in
    *-onnxruntime)
      grep -E "onnxruntime providers: .*CUDAExecutionProvider" "$target_dir/benchmark.log"
      ;;
    resnet50-pytorch|retinanet-pytorch)
      grep -E "pytorch device: cuda(:[0-9]+)?" "$target_dir/benchmark.log"
      ;;
    resnet50-tf)
      grep -E "tensorflow gpus: \[[^]]+\]" "$target_dir/benchmark.log"
      ;;
  esac

  if [[ "$target" == retinanet-* ]]; then
    "$venv_dir/bin/python" tools/accuracy-openimages.py \
      --mlperf-accuracy-file "$output_dir/mlperf_log_accuracy.json" \
      --openimages-dir "$openimages_root" \
      --output-file "$output_dir/openimages-results.json" \
      | tee "$output_dir/accuracy.txt"
  else
    "$venv_dir/bin/python" tools/accuracy-imagenet.py \
      --mlperf-accuracy-file "$output_dir/mlperf_log_accuracy.json" \
      --imagenet-val-file "$DATA_DIR/val_map.txt" \
      --dtype "$dtype" \
      | tee "$output_dir/accuracy.txt"
  fi
  test -s "$output_dir/mlperf_log_accuracy.json"
  test -s "$output_dir/mlperf_log_detail.txt"
  test -s "$output_dir/accuracy.txt"
  date -u +%FT%TZ > "$run_marker"
}

run_build=0
run_run=0
case "$stage" in
  all) run_build=1; run_run=1 ;;
  build) run_build=1 ;;
  run) run_run=1 ;;
esac
if [[ -n "$from" ]]; then
  case "$from" in
    build) run_build=1; run_run=1 ;;
    run) run_run=1 ;;
  esac
fi

if (( run_build )) && [[ ! -f "$build_marker" ]]; then
  do_build 2>&1 | tee "$target_dir/build.log"
fi
if (( run_run )) && [[ ! -f "$run_marker" ]]; then
  do_run 2>&1 | tee "$target_dir/run.log"
  cp "$output_dir/accuracy.txt" "$target_dir/evaluator.log"
fi
