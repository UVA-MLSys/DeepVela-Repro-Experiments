#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "usage: $0 --target <target-id>" >&2
    exit 2
}

[[ $# -eq 2 && $1 == "--target" ]] || usage
target_id=$2
[[ $target_id == "3d-unet" ]] || {
    echo "unknown target: $target_id" >&2
    exit 2
}

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_dir="$script_dir/repo"
target_dir="$script_dir/$target_id"
source_dir="$target_dir/source"
venv_dir="$target_dir/.venv"
raw_view="$target_dir/raw_data"
preprocessed_dir="$target_dir/preprocessed_data"
postprocessed_dir="$target_dir/postprocessed_data"

: "${OUTPUT_DIR:?OUTPUT_DIR must be set}"
: "${CACHE_ROOT:=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache}"
: "${KITS19_RAW_DIR:=$CACHE_ROOT/3d-unet-kits19/kits19_raw_data/kits19/data}"
: "${MODEL_DIR:=$CACHE_ROOT/3d-unet-kits19/model}"
: "${UV_CACHE_DIR:=$CACHE_ROOT/uv}"
export UV_CACHE_DIR
export UV_EXCLUDE_NEWER=2026-11-10

[[ -f "$repo_dir/vision/medical_imaging/3d-unet-kits19/run.py" ]] || {
    echo "missing repository beside runner: $repo_dir" >&2
    exit 1
}
[[ -f "$MODEL_DIR/3dunet_kits19_pytorch.ptc" ]] || {
    echo "missing model: $MODEL_DIR/3dunet_kits19_pytorch.ptc" >&2
    exit 1
}
[[ -d "$KITS19_RAW_DIR/case_00185" ]] || {
    echo "missing KiTS19 input: $KITS19_RAW_DIR" >&2
    exit 1
}

mkdir -p "$target_dir" "$OUTPUT_DIR"
output_dir=$(CDPATH= cd -- "$OUTPUT_DIR" && pwd)

if [[ ! -d "$source_dir" ]]; then
    mkdir -p "$source_dir"
    cp -a "$repo_dir/." "$source_dir/"
fi

# LoadGen 6 distinguishes the rules config (type 0) from user.conf (type 1).
# This source snapshot predates the fourth Python argument, whose new default
# would otherwise incorrectly flag the normal two-config setup as invalid.
run_py="$source_dir/vision/medical_imaging/3d-unet-kits19/run.py"
if grep -Fq 'settings.FromConfig(args.mlperf_conf, "3d-unet", args.scenario)' "$run_py"; then
    sed -i 's/settings.FromConfig(args.mlperf_conf, "3d-unet", args.scenario)$/settings.FromConfig(args.mlperf_conf, "3d-unet", args.scenario, 0)/' "$run_py"
fi

{
    echo "Creating Python 3.11 environment"
    if [[ ! -x "$venv_dir/bin/python" ]]; then
        uv venv --python 3.11 "$venv_dir"
    fi
    uv pip install --python "$venv_dir/bin/python" \
        "numpy==1.26.4" \
        "scipy==1.10.1" \
        "nibabel==5.2.1" \
        "pandas==1.5.3" \
        "torch==2.5.1" \
        "pybind11==2.11.1" \
        "setuptools==75.8.0" \
        "wheel==0.45.1"
    uv pip install --python "$venv_dir/bin/python" --no-build-isolation \
        "$source_dir/loadgen"
    "$venv_dir/bin/python" -c \
        'import mlperf_loadgen, nibabel, numpy, pandas, scipy, torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())'
} 2>&1 | tee "$target_dir/build.log"

mkdir -p "$raw_view"
while IFS= read -r case_path; do
    case_name=${case_path##*/}
    [[ -e "$raw_view/$case_name" ]] || ln -s "$case_path" "$raw_view/$case_name"
done < <(find "$KITS19_RAW_DIR" -mindepth 1 -maxdepth 1 -type d -name 'case_*' | sort)
[[ -e "$raw_view/case_00400" ]] || ln -s "$KITS19_RAW_DIR/case_00185" "$raw_view/case_00400"

benchmark_dir="$source_dir/vision/medical_imaging/3d-unet-kits19"
if [[ ! -f "$preprocessed_dir/preprocessed_files.pkl" ]]; then
    mkdir -p "$preprocessed_dir"
    (
        cd "$benchmark_dir"
        "$venv_dir/bin/python" preprocess.py \
            --raw_data_dir "$raw_view" \
            --results_dir "$preprocessed_dir" \
            --mode preprocess \
            --num_proc 8
    ) 2>&1 | tee "$target_dir/preprocess.log"
else
    echo "Using existing preprocessing at $preprocessed_dir" | tee "$target_dir/preprocess.log"
fi

mkdir -p "$postprocessed_dir" "$target_dir/loadgen_logs"
{
    date --iso-8601=seconds
    nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free \
        --format=csv,noheader
} | tee "$target_dir/gpu_memory.log"
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [[ ! $free_mib =~ ^[0-9]+$ || $free_mib -lt 20000 ]]; then
    echo "insufficient free GPU memory immediately before run: ${free_mib:-unknown} MiB" \
        | tee -a "$target_dir/gpu_memory.log" >&2
    exit 1
fi

(
    cd "$benchmark_dir"
    "$venv_dir/bin/python" -c \
        'import torch; print("pytorch device: " + str(torch.device("cuda:0" if torch.cuda.is_available() else "cpu")), flush=True)'
    PYTHONUNBUFFERED=1 LOG_PATH="$target_dir/loadgen_logs" SKIP_VERIFY_ACCURACY=1 \
        "$venv_dir/bin/python" run.py \
            --backend=pytorch \
            --scenario=Offline \
            --accuracy \
            --model="$MODEL_DIR/3dunet_kits19_pytorch.ptc" \
            --preprocessed_data_dir="$preprocessed_dir" \
            --mlperf_conf="$source_dir/loadgen/mlperf.conf" \
            --user_conf="$benchmark_dir/user.conf"
) 2>&1 | tee "$target_dir/run.log"

cp "$target_dir/loadgen_logs/mlperf_log_accuracy.json" "$output_dir/mlperf_log_accuracy.json"
cp "$target_dir/loadgen_logs/mlperf_log_detail.txt" "$output_dir/mlperf_log_detail.txt"

evaluator_stderr="$target_dir/evaluator_stderr.log"
(
    cd "$benchmark_dir"
    "$venv_dir/bin/python" accuracy_kits.py \
        --log_file="$output_dir/mlperf_log_accuracy.json" \
        --preprocessed_data_dir="$preprocessed_dir" \
        --postprocessed_data_dir="$postprocessed_dir" \
        --num_proc=8
) 2>"$evaluator_stderr" | tee "$output_dir/accuracy.txt" "$target_dir/evaluator.log"
cat "$evaluator_stderr" >&2

"$venv_dir/bin/python" - "$output_dir/accuracy.txt" "$script_dir/report.json" <<'PY' \
    2>&1 | tee "$target_dir/report.log"
import json
import pathlib
import re
import sys

accuracy_path = pathlib.Path(sys.argv[1])
report_path = pathlib.Path(sys.argv[2])
text = accuracy_path.read_text()
match = re.search(
    r"Accuracy: mean = ([0-9.]+), kidney = ([0-9.]+), tumor = ([0-9.]+)",
    text,
)
if not match:
    raise SystemExit("could not parse evaluator accuracy output")
report = {"3d-unet": dict(zip(("mean", "kidney", "tumor"), match.groups()))}
report_path.write_text(json.dumps(report, separators=(",", ":")) + "\n")
print(report_path.read_text(), end="")
PY
