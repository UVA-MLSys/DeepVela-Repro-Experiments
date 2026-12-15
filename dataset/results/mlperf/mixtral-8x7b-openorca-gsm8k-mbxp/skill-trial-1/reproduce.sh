#!/usr/bin/env bash
#SBATCH --job-name=mixtral-reproduce
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --gres=gpu:a100:2
#SBATCH --time=07:30:00

set -euo pipefail

TARGET=""
FROM_STAGE="build"
ONLY_STAGE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="$2"; shift 2 ;;
    --from) FROM_STAGE="$2"; shift 2 ;;
    --stage) ONLY_STAGE="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$TARGET" == "mixtral-8x7b" ]] || { echo "--target mixtral-8x7b is required" >&2; exit 2; }
[[ -n "${OUTPUT_DIR:-}" ]] || { echo "OUTPUT_DIR must be set" >&2; exit 2; }

BASE_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"
TARGET_DIR="$(dirname "$OUTPUT_DIR")"
WORK_DIR="${REPRO_WORK_DIR:-$TARGET_DIR/work}"
SRC_DIR="$WORK_DIR/repo/language/mixtral-8x7b"
VENV="$WORK_DIR/venv"
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
DATASET_FILE="$CACHE_ROOT/mixtral-8x7b/dataset/09292024_mixtral_15k_mintoken2_v1.pkl"
MODEL_DIR="$CACHE_ROOT/mixtral-8x7b/model"
export UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_EXCLUDE_NEWER=2026-11-10
export UV_LINK_MODE=copy
export HF_HOME="$WORK_DIR/huggingface"
export HF_MODULES_CACHE="$HF_HOME/modules"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NLTK_DATA="$WORK_DIR/nltk_data"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export XDG_CACHE_HOME="$WORK_DIR/xdg-cache"
export VLLM_CACHE_ROOT="$WORK_DIR/vllm-cache-${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="$WORK_DIR/torchinductor-cache-${SLURM_JOB_ID:-local}"
export NUMBA_CACHE_DIR="$WORK_DIR/numba-cache"
export CUDA_CACHE_PATH="$WORK_DIR/cuda-cache"
SAMPLE_COUNT="${REPRO_SAMPLE_COUNT:-15000}"
RUN_DATASET="$DATASET_FILE"
if [[ "${REPRO_PREFLIGHT:-0}" == "1" ]]; then
  SAMPLE_COUNT=6
  RUN_DATASET="$WORK_DIR/preflight_dataset.pkl"
fi

mkdir -p "$OUTPUT_DIR" "$WORK_DIR"

stage_selected() {
  local wanted="$1"
  if [[ -n "$ONLY_STAGE" ]]; then [[ "$ONLY_STAGE" == "$wanted" ]]; return; fi
  case "$FROM_STAGE:$wanted" in
    build:build|build:run|build:evaluate|run:run|run:evaluate|evaluate:evaluate) return 0 ;;
    *) return 1 ;;
  esac
}

if stage_selected build; then
  rm -f "$WORK_DIR/.build.success" "$WORK_DIR/.run.success" "$WORK_DIR/.evaluate.success"
  rm -rf "$WORK_DIR/repo" "$VENV" "$HF_HOME" "$NLTK_DATA"
  cp -a "$BASE_DIR/repo" "$WORK_DIR/repo"
  mkdir -p "$HF_HOME"
  cp -a "$CACHE_ROOT/huggingface/modules" "$HF_HOME/modules"
  cp -a "$CACHE_ROOT/uv/nltk_data" "$NLTK_DATA"

  python3.12 - "$SRC_DIR/SUT.py" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
s = p.read_text()
s = s.replace('import torch\n', 'import torch\nfrom vllm import LLM, SamplingParams\n', 1)
start = s.index('    def process_queries(self):')
end = s.index('    def load_model(self):', start)
replacement = '''    def process_queries(self):
        """Run LoadGen's Offline query as one continuously-batched vLLM request."""
        while True:
            qitem = self.query_queue.get()
            if qitem is None:
                break
            query_ids = [q.index for q in qitem]
            prompts = [self.data_object.input_texts[i] for i in query_ids]
            dataset_names = [self.data_object.dataset_names[i] for i in query_ids]
            tik1 = time.time()
            generated = self.model.generate(prompts, self.sampling_params, use_tqdm=True)
            processed_output = []
            stop_tokens = [13, 13940, 28832, 13]
            for result, dataset_name in zip(generated, dataset_names):
                toks = np.asarray(result.outputs[0].token_ids, dtype=np.int32)
                if dataset_name == "MBXP":
                    for j in range(max(0, len(toks) - len(stop_tokens) + 1)):
                        if toks[j:j + len(stop_tokens)].tolist() == stop_tokens:
                            toks = toks[:j + len(stop_tokens)]
                            break
                processed_output.append(toks)
            for query, output in zip(qitem, processed_output):
                response_array = array.array("B", output.tobytes())
                address, size = response_array.buffer_info()
                lg.QuerySamplesComplete([
                    lg.QuerySampleResponse(query.id, address, size, len(output))
                ])
            with self.sample_counter_lock:
                self.sample_counter += len(qitem)
                print(f"Samples run: {self.sample_counter}")
                print(f"\\t==== Total time: {time.time() - tik1}")

'''
s = s[:start] + replacement + s[end:]
start = s.index('    def load_model(self):')
end = s.index('    def get_sut(self):', start)
replacement = '''    def load_model(self):
        available = torch.cuda.is_available()
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        print(f"torch cuda: {available}; GPUs: {names}", flush=True)
        self.model = LLM(
            model=self.model_path,
            tensor_parallel_size=2,
            dtype="float16",
            max_model_len=4096,
            gpu_memory_utilization=0.92,
            trust_remote_code=True,
            distributed_executor_backend="mp",
            seed=0,
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            min_tokens=2,
            max_tokens=1024,
        )
        self.tokenizer = self.model.get_tokenizer()
        print("Loaded model and tokenizer", flush=True)

'''
s = s[:start] + replacement + s[end:]
p.write_text(s)
PY

  {
    echo "uv: $(uv --version)"
    echo "python: $(python3.12 --version)"
    echo "dataset sha256: $(sha256sum "$DATASET_FILE")"
    uv venv --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" --offline \
      'vllm==0.9.2' 'transformers==4.53.2' 'evaluate==0.4.0' 'nltk==3.8.1' \
      'rouge-score==0.1.2' 'sentencepiece==0.2.0' 'pandas' 'patchelf==0.19.3.0'
    uv pip install --python "$VENV/bin/python" --offline "$WORK_DIR/repo/loadgen"
    MOE_EXTENSION="$VENV/lib/python3.12/site-packages/vllm/_moe_C.abi3.so"
    "$VENV/bin/patchelf" --clear-symbol-version log2 "$MOE_EXTENSION"
    "$VENV/bin/python" - "$MOE_EXTENSION" <<'PYELF'
import pathlib, struct, sys
p = pathlib.Path(sys.argv[1])
b = p.read_bytes()
def elf_hash(s):
    h = 0
    for c in s:
        h = (h << 4) + c
        g = h & 0xf0000000
        if g:
            h ^= g >> 24
        h &= ~g
    return h
old, new = b"GLIBC_2.29", b"GLIBC_2.28"
old_hash = struct.pack("<I", elf_hash(old))
new_hash = struct.pack("<I", elf_hash(new))
if b.count(old) == 2:
    assert b.count(old_hash) == 1
    p.write_bytes(b.replace(old, new).replace(old_hash, new_hash))
elif b.count(new) == 2:
    assert b.count(new_hash) == 1
else:
    raise RuntimeError("unexpected _moe_C glibc version record")
PYELF
    MXEVAL_SRC="$(find "$UV_CACHE_DIR/git-v0/checkouts" -type d -path '*/e09974f/mxeval' -print -quit)"
    [[ -n "$MXEVAL_SRC" ]] || { echo "cached MXEval commit e09974f not found" >&2; exit 1; }
    SITE_PACKAGES="$("$VENV/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
    cp -a "$MXEVAL_SRC" "$SITE_PACKAGES/mxeval"
    "$VENV/bin/python" - <<'PYTS'
import pathlib
import mxeval.execution
p = pathlib.Path(mxeval.execution.__file__)
s = p.read_text()
old = '''        compile_command_lambda=lambda x: f"npx tsc {x} --target es5 --lib es2016".split(),
        subprocess_command_lambda=lambda x: ["node", f"{x}.js"],'''
new = '''        compile_command_lambda=None,
        subprocess_command_lambda=lambda x: ["node", "--experimental-strip-types", f"{x}.ts"],'''
if old not in s:
    raise RuntimeError("expected MXEval TypeScript command was not found")
p.write_text(s.replace(old, new, 1))
PYTS
    "$VENV/bin/python" -c 'import torch,vllm,mlperf_loadgen; print("torch",torch.__version__,"vllm",vllm.__version__)'
    if [[ "${REPRO_PREFLIGHT:-0}" == "1" ]]; then
      "$VENV/bin/python" - "$DATASET_FILE" "$RUN_DATASET" <<'PYDATA'
import pandas as pd, sys
d = pd.read_pickle(sys.argv[1])
# Include short and long prompts from each of the three contiguous sub-workloads.
d.loc[[4612, 1909, 5500, 9713, 12760, 11787]].reset_index(drop=True).to_pickle(sys.argv[2])
print(pd.read_pickle(sys.argv[2])[["dataset", "id"]])
PYDATA
    fi
  } 2>&1 | tee "$OUTPUT_DIR/build.log"
  touch "$WORK_DIR/.build.success"
fi

if stage_selected run; then
  [[ -f "$WORK_DIR/.build.success" ]] || { echo "build stage has not succeeded" >&2; exit 1; }
  rm -f "$WORK_DIR/.run.success" "$WORK_DIR/.evaluate.success"
  rm -rf "$SRC_DIR/loadgen-logs" "$SRC_DIR/run_outputs"
  mkdir -p "$SRC_DIR/run_outputs"
  cd "$SRC_DIR"
  "$VENV/bin/python" -u main.py --scenario Offline --accuracy \
    --model-path "$MODEL_DIR" --user-conf user.conf \
    --total-sample-count "$SAMPLE_COUNT" --batch-size "$SAMPLE_COUNT" \
    --dataset-path "$RUN_DATASET" --output-log-dir loadgen-logs \
    --dtype float16 --device cuda:0 2>&1 | tee "$OUTPUT_DIR/run.log"
  cp loadgen-logs/mlperf_log_accuracy.json "$OUTPUT_DIR/mlperf_log_accuracy.json"
  cp loadgen-logs/mlperf_log_detail.txt "$OUTPUT_DIR/mlperf_log_detail.txt"
  touch "$WORK_DIR/.run.success"
fi

if stage_selected evaluate; then
  [[ -f "$WORK_DIR/.run.success" ]] || { echo "run stage has not succeeded" >&2; exit 1; }
  rm -f "$WORK_DIR/.evaluate.success"
  if type module >/dev/null 2>&1; then
    module load nodejs/24.22.1 ruby/3.4.3
  fi
  cd "$SRC_DIR"
  "$VENV/bin/python" -u evaluate-accuracy.py \
    --checkpoint-path "$MODEL_DIR" \
    --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
    --dataset-file "$RUN_DATASET" --dtype int32 --n_workers 16 \
    2>&1 | tee "$OUTPUT_DIR/evaluator.log" | tee "$OUTPUT_DIR/accuracy.txt"
  touch "$WORK_DIR/.evaluate.success"
fi
