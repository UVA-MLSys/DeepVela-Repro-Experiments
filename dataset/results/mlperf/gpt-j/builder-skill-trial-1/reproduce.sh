#!/bin/bash
#SBATCH --job-name=gpt-j-accuracy
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=30:00:00
#SBATCH --output=slurm-%j.log

set -euo pipefail

TARGET=""
MODE="all"
START_STAGE="build"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      TARGET="${2:-}"
      shift 2
      ;;
    --stage)
      MODE="stage"
      START_STAGE="${2:-}"
      shift 2
      ;;
    --from)
      MODE="from"
      START_STAGE="${2:-}"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$TARGET" != "gpt-j" ]]; then
  echo "usage: ./reproduce.sh --target gpt-j [--stage build|run|evaluate | --from build|run|evaluate]" >&2
  exit 2
fi
case "$START_STAGE" in
  build|run|evaluate) ;;
  *) echo "invalid stage: $START_STAGE" >&2; exit 2 ;;
esac

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  ROOT="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

: "${CACHE_ROOT:=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache}"
: "${DATASET_FILE:=$CACHE_ROOT/gpt-j/data/cnn_eval.json}"
: "${MODEL_DIR:=$CACHE_ROOT/gpt-j/model}"
: "${UV_CACHE_DIR:=$CACHE_ROOT/uv}"
: "${OUTPUT_DIR:=$ROOT/gpt-j/out}"
: "${MAX_EXAMPLES_OVERRIDE:=13368}"

if [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$ROOT/$OUTPUT_DIR"
fi
JOB_DIR="$(dirname "$OUTPUT_DIR")"
WORK_DIR="$JOB_DIR/work"
SRC_DIR="$WORK_DIR/src"
VENV="$WORK_DIR/venv"
PYTHON_INSTALL_DIR="$CACHE_ROOT/uv-python"

export CACHE_ROOT DATASET_FILE MODEL_DIR UV_CACHE_DIR OUTPUT_DIR
export UV_EXCLUDE_NEWER=2026-11-10
export UV_PYTHON_INSTALL_DIR="$PYTHON_INSTALL_DIR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DATASETS_OFFLINE=1
export NLTK_DATA="$UV_CACHE_DIR/nltk_data"
export TOKENIZERS_PARALLELISM=false
export GPTJ_BEAM_SIZE=4
export LOG_PATH="$OUTPUT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

mkdir -p "$JOB_DIR" "$OUTPUT_DIR" "$WORK_DIR"

if [[ ! -f "$ROOT/repo/language/gpt-j/main.py" ]]; then
  echo "fresh repository not found at $ROOT/repo" >&2
  exit 1
fi
if [[ ! -f "$DATASET_FILE" || ! -f "$MODEL_DIR/config.json" ]]; then
  echo "required fixed inputs are missing" >&2
  exit 1
fi

stage_index() {
  case "$1" in
    build) echo 0 ;;
    run) echo 1 ;;
    evaluate) echo 2 ;;
  esac
}

should_run() {
  local candidate="$1"
  if [[ "$MODE" == "stage" ]]; then
    [[ "$candidate" == "$START_STAGE" ]]
  else
    [[ "$(stage_index "$candidate")" -ge "$(stage_index "$START_STAGE")" ]]
  fi
}

if [[ "$MODE" == "from" || "$MODE" == "all" ]]; then
  start_i="$(stage_index "$START_STAGE")"
  if [[ "$start_i" -le 0 ]]; then
    rm -f "$JOB_DIR/build.success" "$JOB_DIR/run.success" "$JOB_DIR/evaluate.success"
    rm -f "$JOB_DIR/build.log" "$JOB_DIR/run.log" "$JOB_DIR/evaluator.log"
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/accuracy.txt"
  elif [[ "$start_i" -le 1 ]]; then
    rm -f "$JOB_DIR/run.success" "$JOB_DIR/evaluate.success" "$JOB_DIR/run.log" "$JOB_DIR/evaluator.log"
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/accuracy.txt"
  else
    rm -f "$JOB_DIR/evaluate.success" "$JOB_DIR/evaluator.log" "$OUTPUT_DIR/accuracy.txt"
  fi
fi

build_stage() {
  if [[ -e "$VENV" || -e "$SRC_DIR" ]]; then
    case "$WORK_DIR" in
      "$JOB_DIR"/work)
        rm -rf "$VENV" "$SRC_DIR"
        ;;
      *)
        echo "refusing to clear unexpected work path: $WORK_DIR" >&2
        exit 1
        ;;
    esac
  fi
  mkdir -p "$SRC_DIR"
  cp -a "$ROOT/repo/language/gpt-j" "$SRC_DIR/gpt-j"
  cp -a "$ROOT/repo/loadgen" "$SRC_DIR/loadgen"

  SRC_DIR="$SRC_DIR" python - <<'PY'
import os
from pathlib import Path

src = Path(os.environ["SRC_DIR"])

def replace(rel, old, new):
    path = src / rel
    text = path.read_text()
    if old not in text:
        raise SystemExit(f"expected source text absent in {path}: {old!r}")
    path.write_text(text.replace(old, new))

replace("gpt-j/dataset.py", 'self.model_name = "EleutherAI/gpt-j-6B"',
        'self.model_name = os.environ["MODEL_DIR"]')
replace("gpt-j/backend_PyTorch.py", 'self.model_name = "EleutherAI/gpt-j-6B"',
        'self.model_name = os.environ["MODEL_DIR"]')
replace("gpt-j/backend_PyTorch.py", 'self.model.to(self.device)',
        'self.model.to(self.device)\n            print(f"pytorch device: {next(self.model.parameters()).device}")')
replace("gpt-j/evaluation.py", 'model_name = "EleutherAI/gpt-j-6B"',
        'model_name = os.environ["MODEL_DIR"]')
replace("gpt-j/evaluation.py", 'import evaluate', 'from local_rouge import load_rouge')
replace("gpt-j/evaluation.py", 'metric = evaluate.load("rouge")', 'metric = load_rouge()')
replace("gpt-j/evaluation.py", '    nltk.download("punkt")\n    nltk.download(\'punkt_tab\')\n', '')
replace("loadgen/setup.py", '    "trace_generator.h",\n', '')
PY

  cat > "$SRC_DIR/gpt-j/local_rouge.py" <<'PY'
from rouge_score import rouge_scorer


class LocalRouge:
    def compute(self, predictions, references, use_stemmer=False, use_aggregator=True):
        if use_aggregator:
            raise ValueError("this benchmark requires use_aggregator=False")
        types = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
        scorer = rouge_scorer.RougeScorer(types, use_stemmer=use_stemmer)
        scores = [scorer.score(reference, prediction)
                  for reference, prediction in zip(references, predictions)]
        return {key: [score[key].fmeasure for score in scores] for key in types}


def load_rouge():
    return LocalRouge()
PY

  uv venv --offline --python 3.10 "$VENV"
  uv pip install --offline --python "$VENV/bin/python" \
    'torch==2.1.2' 'transformers==4.31.0' \
    'datasets==2.14.4' 'evaluate==0.4.0' 'accelerate==0.21.0' \
    'numpy==1.26.4' 'pyarrow==14.0.2' 'pandas==2.1.4' \
    'fsspec==2023.6.0' 'nltk==3.8.1' 'rouge_score==0.1.2' \
    'pybind11==2.11.1' 'setuptools==69.5.1' 'wheel==0.40.0' simplejson
  CFLAGS="-std=c++14 -O3" uv pip install --offline --no-build-isolation \
    --python "$VENV/bin/python" "$SRC_DIR/loadgen"
  "$VENV/bin/python" -m pip freeze 2>/dev/null || \
    uv pip freeze --python "$VENV/bin/python"
  "$VENV/bin/python" - <<'PY'
import mlperf_loadgen
import nltk
import numpy
import rouge_score
import torch
import transformers
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("transformers", transformers.__version__)
print("numpy", numpy.__version__)
print("nltk punkt", nltk.data.find("tokenizers/punkt"))
PY
  touch "$JOB_DIR/build.success"
}

run_stage() {
  if [[ ! -f "$JOB_DIR/build.success" ]]; then
    echo "build stage has not succeeded" >&2
    exit 1
  fi
  "$VENV/bin/python" - <<'PY'
import json, os
with open(os.environ["DATASET_FILE"]) as f:
    data = json.load(f)
assert len(data) == 13368, len(data)
assert all(set(("instruction", "input", "output")) <= set(row) for row in data)
PY
  nvidia-smi
  cd "$SRC_DIR/gpt-j"
  (
    while true; do
      date -u '+%Y-%m-%dT%H:%M:%SZ'
      nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu \
        --format=csv,noheader,nounits
      sleep 5
    done
  ) > "$JOB_DIR/gpu_memory.log" 2>&1 &
  monitor_pid=$!
  trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' RETURN
  /usr/bin/time -v "$VENV/bin/python" main.py \
    --scenario=Offline --accuracy --gpu --dtype=float32 \
    --model-path="$MODEL_DIR" --dataset-path="$DATASET_FILE" \
    --max_examples="$MAX_EXAMPLES_OVERRIDE"
  kill "$monitor_pid" 2>/dev/null || true
  wait "$monitor_pid" 2>/dev/null || true
  trap - RETURN
  test -s "$OUTPUT_DIR/mlperf_log_accuracy.json"
  test -s "$OUTPUT_DIR/mlperf_log_detail.txt"
  touch "$JOB_DIR/run.success"
}

evaluate_stage() {
  if [[ ! -f "$JOB_DIR/run.success" ]]; then
    echo "run stage has not succeeded" >&2
    exit 1
  fi
  cd "$SRC_DIR/gpt-j"
  /usr/bin/time -v "$VENV/bin/python" evaluation.py \
    --mlperf-accuracy-file="$OUTPUT_DIR/mlperf_log_accuracy.json" \
    --dataset-file="$DATASET_FILE"
  touch "$JOB_DIR/evaluate.success"
}

if should_run build; then
  build_started="$SECONDS"
  build_stage > >(tee "$JOB_DIR/build.log") 2>&1
  echo "build wall seconds: $((SECONDS - build_started))" | tee -a "$JOB_DIR/build.log"
fi
if should_run run; then
  run_stage > >(tee "$JOB_DIR/run.log") 2>&1
fi
if should_run evaluate; then
  evaluate_stage \
    > >(tee "$OUTPUT_DIR/accuracy.txt" "$JOB_DIR/evaluator.log") \
    2> >(tee -a "$JOB_DIR/evaluator.log" >&2)
fi
