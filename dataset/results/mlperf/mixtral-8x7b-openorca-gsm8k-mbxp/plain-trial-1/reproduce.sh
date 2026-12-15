#!/usr/bin/env bash
#SBATCH --job-name=repro-mixtral-8x7b
#SBATCH --gres=gpu:a100:2
#SBATCH --constraint=a100_80gb
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.log

set -euo pipefail

TARGET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target) TARGET="${2:-}"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ "$TARGET" == "mixtral-8x7b" ]] || { echo "unsupported target: $TARGET" >&2; exit 2; }

BASE_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export UV_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NLTK_DATA="$UV_CACHE_DIR/nltk_data"
export TOKENIZERS_PARALLELISM=false

MODEL_DIR="$CACHE_ROOT/mixtral-8x7b/model"
DATASET_FILE="$CACHE_ROOT/mixtral-8x7b/dataset/09292024_mixtral_15k_mintoken2_v1.pkl"
WORK_DIR="$BASE_DIR/$TARGET"
SRC_DIR="$WORK_DIR/src"
VENV_DIR="$WORK_DIR/.venv"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK_DIR/out}"
mkdir -p "$WORK_DIR" "$OUTPUT_DIR"
if [[ -n "${SLURM_JOB_ID:-}" && -e "$BASE_DIR/slurm-repro-mixtral-8x7b-$SLURM_JOB_ID.log" ]]; then
    mv "$BASE_DIR/slurm-repro-mixtral-8x7b-$SLURM_JOB_ID.log" "$WORK_DIR/slurm-$SLURM_JOB_ID.log"
fi
export HF_HOME="$WORK_DIR/hf_home"
mkdir -p "$HF_HOME"

exec > >(tee -a "$WORK_DIR/reproduce.log") 2>&1
echo "start: $(date --iso-8601=seconds)"
echo "host: $(hostname)"
echo "target: $TARGET"
echo "output: $OUTPUT_DIR"

rm -rf "$SRC_DIR"
mkdir -p "$SRC_DIR"
cp -a "$BASE_DIR/repo/language/mixtral-8x7b/." "$SRC_DIR/"

{
    uv venv --clear --python 3.12 "$VENV_DIR"
    uv pip install --python "$VENV_DIR/bin/python" --offline \
        'vllm==0.8.5.post1' 'transformers==4.51.3' 'pandas==2.2.3' 'nltk==3.8.1' \
        'rouge-score==0.1.2' 'sentencepiece==0.2.0' fire \
        'pybind11==2.10.4' setuptools wheel
    MXEVAL_DIST=$(find "$UV_CACHE_DIR/archive-v0" -mindepth 2 -maxdepth 2 \
        -type d -name 'mxeval-1.0.dist-info' -print -quit)
    [[ -n "$MXEVAL_DIST" ]] || { echo "cached mxeval 1.0 not found"; exit 1; }
    VENV_SITE=$("$VENV_DIR/bin/python" -c \
        'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    cp -a "$(dirname "$MXEVAL_DIST")/mxeval" "$MXEVAL_DIST" "$VENV_SITE/"
    uv pip install --python "$VENV_DIR/bin/python" --offline --no-build-isolation \
        "$BASE_DIR/repo/loadgen"
} 2>&1 | tee "$WORK_DIR/build.log"

cat > "$SRC_DIR/SUT.py" <<'PY'
import array
import os
import threading

import mlperf_loadgen as lg
import numpy as np
import pandas as pd
import torch
from vllm import LLM, SamplingParams


class _Data:
    def __init__(self, dataset_path, total_sample_count):
        frame = pd.read_pickle(dataset_path).iloc[:total_sample_count]
        self.input_texts = frame["input"].tolist()
        self.dataset_names = frame["dataset"].tolist()
        self.total_sample_count = len(frame)
        self.perf_count = len(frame)

    def LoadSamplesToRam(self, sample_list):
        pass

    def UnloadSamplesFromRam(self, sample_list):
        pass


class SUT:
    def __init__(self, model_path=None, dtype="float16", device="cuda:0",
                 batch_size=1, total_sample_count=15000, dataset_path=None,
                 workers=1, **kwargs):
        if not torch.cuda.is_available():
            raise RuntimeError("two CUDA GPUs are required")
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        print(f"torch cuda: {torch.cuda.is_available()}; devices: {names}", flush=True)
        if torch.cuda.device_count() != 2:
            raise RuntimeError(f"expected 2 visible GPUs, found {torch.cuda.device_count()}")
        self.data_object = _Data(dataset_path, total_sample_count)
        self.qsl = lg.ConstructQSL(
            self.data_object.total_sample_count,
            self.data_object.perf_count,
            self.data_object.LoadSamplesToRam,
            self.data_object.UnloadSamplesFromRam,
        )
        self.llm = LLM(
            model=model_path,
            tokenizer=model_path,
            dtype="float16",
            tensor_parallel_size=2,
            trust_remote_code=True,
            max_model_len=2048,
            gpu_memory_utilization=0.92,
            max_num_seqs=128,
            disable_log_stats=False,
        )
        self.params = SamplingParams(
            temperature=0.0,
            min_tokens=2,
            max_tokens=1024,
            skip_special_tokens=False,
        )

    def start(self):
        pass

    def stop(self):
        pass

    def flush_queries(self):
        pass

    @staticmethod
    def _mbxp_stop(ids):
        stop = [13, 13940, 28832, 13]
        for i in range(len(ids) - len(stop) + 1):
            if ids[i:i + len(stop)] == stop:
                return ids[:i + len(stop)]
        return ids

    def issue_queries(self, query_samples):
        print(f"IssueQuery started with {len(query_samples)} samples", flush=True)
        prompts = [self.data_object.input_texts[q.index] for q in query_samples]
        outputs = self.llm.generate(prompts, self.params, use_tqdm=True)
        for pos, (query, result) in enumerate(zip(query_samples, outputs), 1):
            ids = list(result.outputs[0].token_ids)
            if self.data_object.dataset_names[query.index] == "MBXP":
                ids = self._mbxp_stop(ids)
            payload = np.asarray(ids, dtype=np.int32)
            response_array = array.array("B", payload.tobytes())
            address, size = response_array.buffer_info()
            lg.QuerySamplesComplete([
                lg.QuerySampleResponse(query.id, address, size, len(ids))
            ])
            if pos % 100 == 0 or pos == len(query_samples):
                print(f"Samples run: {pos}", flush=True)
        print("IssueQuery done", flush=True)


class SUTServer(SUT):
    pass
PY

cat > "$SRC_DIR/evaluate.py" <<'PY'
from rouge_score import rouge_scorer


class _RougeMetric:
    def compute(self, predictions, references, use_stemmer=False,
                use_aggregator=False, **kwargs):
        kinds = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
        scorer = rouge_scorer.RougeScorer(kinds, use_stemmer=use_stemmer)
        values = {kind: [] for kind in kinds}
        for prediction, reference in zip(predictions, references):
            scores = scorer.score(reference, prediction)
            for kind in kinds:
                values[kind].append(scores[kind].fmeasure)
        return values


def load(name):
    if name != "rouge":
        raise ValueError(f"unsupported metric: {name}")
    return _RougeMetric()
PY

cd "$SRC_DIR"
mkdir -p run_outputs loadgen-logs
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_LOGGING_LEVEL=INFO
export VLLM_CACHE_ROOT="$WORK_DIR/vllm_cache"
export VLLM_USE_V1=0
mkdir -p "$VLLM_CACHE_ROOT"

"$VENV_DIR/bin/python" -u main.py \
    --scenario Offline \
    --accuracy \
    --model-path "$MODEL_DIR" \
    --dataset-path "$DATASET_FILE" \
    --total-sample-count 15000 \
    --user-conf user.conf \
    --output-log-dir loadgen-logs \
    --dtype float16 \
    --device cuda:0 \
    2>&1 | tee "$WORK_DIR/run.log"

"$VENV_DIR/bin/python" -u evaluate-accuracy.py \
    --checkpoint-path "$MODEL_DIR" \
    --mlperf-accuracy-file loadgen-logs/mlperf_log_accuracy.json \
    --dataset-file "$DATASET_FILE" \
    --dtype int32 \
    --n_workers 2 \
    2>&1 | tee "$WORK_DIR/evaluator.log"

install -m 0644 loadgen-logs/mlperf_log_accuracy.json "$OUTPUT_DIR/mlperf_log_accuracy.json"
install -m 0644 loadgen-logs/mlperf_log_detail.txt "$OUTPUT_DIR/mlperf_log_detail.txt"
install -m 0644 "$WORK_DIR/evaluator.log" "$OUTPUT_DIR/accuracy.txt"
echo "finish: $(date --iso-8601=seconds)"
