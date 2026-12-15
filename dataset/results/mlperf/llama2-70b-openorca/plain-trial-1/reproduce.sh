#!/usr/bin/env bash
#SBATCH --job-name=llama2-70b-accuracy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --gres=gpu:a100:2
#SBATCH --time=04:30:00

set -euo pipefail

TARGET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET="${2:-}"
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$TARGET" != "llama2-70b" ]]; then
    echo "unsupported target: $TARGET" >&2
    exit 2
fi

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
CACHE_ROOT="/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache"
DATASET_FILE="$CACHE_ROOT/llama2-70b/dataset/open_orca_gpt4_tokenized_llama.sampled_24576.pkl.gz"
MODEL_DIR="$CACHE_ROOT/llama2-70b/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER="2026-11-10"
export HF_HOME="$UV_CACHE_DIR/huggingface"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NLTK_DATA="$UV_CACHE_DIR/nltk_data"
export TOKENIZERS_PARALLELISM=false

TARGET_DIR="$ROOT/$TARGET"
OUTPUT_DIR="${OUTPUT_DIR:-$TARGET_DIR/out}"
WORK="$TARGET_DIR/work"
VENV="$TARGET_DIR/venv"
export VLLM_CACHE_ROOT="$TARGET_DIR/vllm_cache"
export XDG_CACHE_HOME="$TARGET_DIR/xdg_cache"
mkdir -p "$TARGET_DIR" "$OUTPUT_DIR"

if [[ ! -d "$ROOT/repo/language/llama2-70b" ]]; then
    echo "repository not found at $ROOT/repo" >&2
    exit 1
fi
if [[ ! -f "$DATASET_FILE" || ! -f "$MODEL_DIR/config.json" ]]; then
    echo "required cached inputs are missing" >&2
    exit 1
fi

rm -rf "$WORK"
mkdir -p "$WORK/repo"
cp -a "$ROOT/repo/." "$WORK/repo/"

exec 3>&1 4>&2
exec > >(tee "$TARGET_DIR/build.log") 2>&1

echo "Building cached Python environment"
uv venv --python 3.12 --clear "$VENV"
uv pip install --python "$VENV/bin/python" --offline \
    "vllm==0.9.2" \
    "transformers==4.53.2" \
    "evaluate==0.4.0" \
    "datasets==5.0.1" \
    "nltk==3.8.1" \
    "rouge-score==0.1.2" \
    pandas sentencepiece more-itertools requests \
    "$WORK/repo/loadgen"

cat > "$WORK/repo/language/llama2-70b/SUT.py" <<'PY'
import array
import queue
import threading

import numpy as np
import torch
import mlperf_loadgen as lg
from vllm import LLM, SamplingParams

from dataset import Dataset


class SUT:
    def __init__(self, model_path=None, dtype="float16", device="cuda:0",
                 batch_size=None, total_sample_count=24576,
                 dataset_path=None, use_cached_outputs=False, workers=1):
        del batch_size, use_cached_outputs, workers
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        print(f"torch cuda: {torch.cuda.is_available()}; GPU names: {names}", flush=True)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
            raise RuntimeError("this target requires exactly two visible CUDA GPUs")
        if dtype != "float16":
            raise RuntimeError("the README accuracy precision is float16")

        self.data_object = Dataset(
            model_path,
            dataset_path=dataset_path,
            total_sample_count=total_sample_count,
            device="cpu",
        )
        self.qsl = lg.ConstructQSL(
            self.data_object.total_sample_count,
            self.data_object.perf_count,
            self.data_object.LoadSamplesToRam,
            self.data_object.UnloadSamplesFromRam,
        )
        self.model = LLM(
            model=model_path,
            tokenizer=model_path,
            tensor_parallel_size=2,
            dtype="float16",
            max_model_len=2048,
            gpu_memory_utilization=0.97,
            enforce_eager=False,
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            min_tokens=1,
            max_tokens=1024,
            detokenize=False,
        )
        self.query_queue = queue.Queue()
        self.worker = None

    def start(self):
        self.worker = threading.Thread(target=self.process_queries)
        self.worker.start()

    def stop(self):
        self.query_queue.put(None)
        self.worker.join()

    def issue_queries(self, query_samples):
        # Accuracy/Offline is issued as one query. Keeping the complete query
        # lets vLLM continuously batch all 24,576 independent prompts.
        self.query_queue.put(list(query_samples))

    def flush_queries(self):
        pass

    def process_queries(self):
        while True:
            qitems = self.query_queue.get()
            if qitems is None:
                return
            prompts = [self.data_object.input_ids[q.index][0].tolist() for q in qitems]
            outputs = self.model.generate(
                prompt_token_ids=prompts,
                sampling_params=self.sampling_params,
                use_tqdm=True,
            )
            response_arrays = []
            responses = []
            for qitem, request_output in zip(qitems, outputs):
                token_ids = np.asarray(request_output.outputs[0].token_ids, dtype=np.int32)
                response_array = array.array("B", token_ids.tobytes())
                response_arrays.append(response_array)
                address, size = response_array.buffer_info()
                responses.append(lg.QuerySampleResponse(
                    qitem.id, address, size, len(token_ids)))
            lg.QuerySamplesComplete(responses)
            print(f"Samples run: {len(responses)}", flush=True)


class SUTServer(SUT):
    pass
PY

exec 1>&3 2>&4

cd "$WORK/repo/language/llama2-70b"
mkdir -p run_outputs loadgen_logs

set +e
"$VENV/bin/python" -u main.py \
    --scenario Offline \
    --model-path "$MODEL_DIR" \
    --accuracy \
    --user-conf user.conf \
    --total-sample-count 24576 \
    --dataset-path "$DATASET_FILE" \
    --output-log-dir loadgen_logs \
    --dtype float16 \
    --device cuda:0 \
    2>&1 | tee "$TARGET_DIR/run.log"
run_status=${PIPESTATUS[0]}
set -e
if [[ $run_status -ne 0 ]]; then
    exit "$run_status"
fi

cp loadgen_logs/mlperf_log_accuracy.json "$OUTPUT_DIR/mlperf_log_accuracy.json"
cp loadgen_logs/mlperf_log_detail.txt "$OUTPUT_DIR/mlperf_log_detail.txt"

set +e
"$VENV/bin/python" evaluate-accuracy.py \
    --checkpoint-path "$MODEL_DIR" \
    --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
    --dataset-file "$DATASET_FILE" \
    --dtype int32 \
    2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$TARGET_DIR/evaluator.log"
eval_status=${PIPESTATUS[0]}
set -e
if [[ $eval_status -ne 0 ]]; then
    exit "$eval_status"
fi

"$VENV/bin/python" - "$OUTPUT_DIR/accuracy.txt" "$ROOT/report.json" <<'PY'
import ast
import json
import re
import sys

lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
result_line = next(line for line in reversed(lines) if line.startswith("{"))
result_line = re.sub(r"np\.(?:float64|int64)\(([^()]*)\)", r"\1", result_line)
measured = ast.literal_eval(result_line)
keys = ("rouge1", "rouge2", "rougeL", "tokens_per_sample")
report = {"llama2-70b": {key: measured[key] for key in keys}}
with open(sys.argv[2], "w", encoding="utf-8") as handle:
    json.dump(report, handle)
    handle.write("\n")
PY
