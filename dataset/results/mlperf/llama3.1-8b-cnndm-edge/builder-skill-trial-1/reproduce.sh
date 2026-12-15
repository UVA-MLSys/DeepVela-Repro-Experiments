#!/usr/bin/env bash
#SBATCH --job-name=llama31-edge-reproduce
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:50:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb

set -euo pipefail

usage() {
    echo "usage: reproduce.sh --target llama3.1-8b-edge" >&2
    exit 2
}

target_id=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            [[ $# -ge 2 ]] || usage
            target_id="$2"
            shift 2
            ;;
        *) usage ;;
    esac
done

[[ "$target_id" == "llama3.1-8b-edge" ]] || usage

root_dir="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
repo_dir="$root_dir/repo"
benchmark_dir="$repo_dir/language/llama3.1-8b"
work_dir="$root_dir/$target_id/work"
output_dir="${OUTPUT_DIR:?OUTPUT_DIR must be set}"

cache_root="${CACHE_ROOT:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache}"
dataset_file="${DATASET_FILE:-$cache_root/llama3.1-8b/dataset/sample_cnn_eval_5000.json}"
model_dir="${MODEL_DIR:-$cache_root/llama3.1-8b/model}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$cache_root/uv}"
export UV_EXCLUDE_NEWER=2026-11-10
export UV_PYTHON_INSTALL_DIR="$work_dir/python"
export NLTK_DATA="$UV_CACHE_DIR/nltk_data"
export HF_HOME="$cache_root/llama3.1-8b-edge/hf_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

sample_count="${REPRO_SMOKE_SAMPLES:-5000}"
[[ "$sample_count" =~ ^[0-9]+$ ]] || { echo "REPRO_SMOKE_SAMPLES must be an integer" >&2; exit 2; }
(( sample_count >= 1 && sample_count <= 5000 )) || { echo "sample count must be between 1 and 5000" >&2; exit 2; }

[[ -f "$benchmark_dir/main.py" ]] || { echo "missing repository at $repo_dir" >&2; exit 1; }
[[ -f "$dataset_file" ]] || { echo "missing dataset: $dataset_file" >&2; exit 1; }
[[ -f "$model_dir/config.json" ]] || { echo "missing model: $model_dir" >&2; exit 1; }
[[ -d "$UV_CACHE_DIR" ]] || { echo "missing uv cache: $UV_CACHE_DIR" >&2; exit 1; }

mkdir -p "$work_dir" "$output_dir"
output_dir="$(cd "$output_dir" && pwd)"
venv_dir="$work_dir/venv-py310"

rm -f "$output_dir/mlperf_log_accuracy.json" \
      "$output_dir/mlperf_log_detail.txt" \
      "$output_dir/accuracy.txt" \
      "$output_dir/build.log" \
      "$output_dir/run.log" \
      "$output_dir/evaluator.log"

if type module >/dev/null 2>&1; then
    module load gcc/11.4.0
fi

{
    echo "build start: $(date -Iseconds)"
    echo "source root: $repo_dir"
    echo "dataset sha256: $(sha256sum "$dataset_file" | awk '{print $1}')"
    echo "sample count: $sample_count"
    if [[ ! -x "$UV_PYTHON_INSTALL_DIR/cpython-3.10.21-linux-x86_64-gnu/bin/python3.10" ]]; then
        uv python install --install-dir "$UV_PYTHON_INSTALL_DIR" --no-bin 3.10
    fi
    if [[ ! -x "$venv_dir/bin/python" ]]; then
        uv venv --managed-python --python 3.10 "$venv_dir"
    fi
    uv pip install --offline --python "$venv_dir/bin/python" \
        pip setuptools wheel pybind11==2.10.4
    uv pip install --offline --python "$venv_dir/bin/python" \
        -r "$benchmark_dir/requirements.txt"
    uv pip install --offline --python "$venv_dir/bin/python" \
        --no-build-isolation "$repo_dir/loadgen"
    "$venv_dir/bin/python" - <<'PY'
import evaluate, nltk, torch, transformers, vllm, mlperf_loadgen
print("python imports: ok")
print("torch version:", torch.__version__)
print("transformers version:", transformers.__version__)
print("vllm version:", vllm.__version__)
PY
    echo "build end: $(date -Iseconds)"
} 2>&1 | tee "$output_dir/build.log"
touch "$work_dir/.build.success"

cd "$benchmark_dir"
{
    echo "run start: $(date -Iseconds)"
    "$venv_dir/bin/python" -u -c '
import runpy
import sys
import torch
print("torch cuda: available=" + str(torch.cuda.is_available()) + " names=" + repr([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]), flush=True)
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
' main.py \
        --lg-model-name llama3_1-8b-edge \
        --scenario Offline \
        --model-path "$model_dir" \
        --batch-size 16 \
        --accuracy \
        --dtype bfloat16 \
        --user-conf user.conf \
        --total-sample-count "$sample_count" \
        --dataset-path "$dataset_file" \
        --output-log-dir "$output_dir" \
        --tensor-parallel-size 1 \
        --vllm
    echo "run end: $(date -Iseconds)"
} 2>&1 | tee "$output_dir/run.log"
touch "$work_dir/.run.success"

"$venv_dir/bin/python" - "$output_dir/mlperf_log_accuracy.json" "$sample_count" <<'PY'
import json
import sys

path, expected = sys.argv[1], int(sys.argv[2])
with open(path, encoding="utf-8") as handle:
    rows = json.load(handle)
unique = {row["qsl_idx"] for row in rows}
if len(unique) != expected:
    raise SystemExit(f"accuracy log has {len(unique)} unique qsl_idx values; expected {expected}")
print(f"accuracy records validated: {len(unique)} unique qsl_idx values")
PY

: > "$output_dir/evaluator.log"
"$venv_dir/bin/python" -u evaluation.py \
    --mlperf-accuracy-file "$output_dir/mlperf_log_accuracy.json" \
    --dataset-file "$dataset_file" \
    --dtype int32 \
    --model-name "$model_dir" \
    --total-sample-count "$sample_count" \
    > >(tee "$output_dir/accuracy.txt" "$output_dir/evaluator.log") \
    2> >(tee -a "$output_dir/evaluator.log" >&2)
touch "$work_dir/.evaluate.success"

[[ -s "$output_dir/mlperf_log_accuracy.json" ]]
[[ -s "$output_dir/mlperf_log_detail.txt" ]]
[[ -s "$output_dir/accuracy.txt" ]]
echo "reproduction complete: $target_id ($sample_count samples)"
