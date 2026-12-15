#!/usr/bin/env bash
#SBATCH --job-name=mixtral-reproduce
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=300G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:a100:2
#SBATCH --output=slurm-%j.log

set -euo pipefail

TARGET=""
STAGE=""
FROM=""
SMOKE=0
while (($#)); do
  case "$1" in
    --target) TARGET=${2:?missing target}; shift 2 ;;
    --stage) STAGE=${2:?missing stage}; shift 2 ;;
    --from) FROM=${2:?missing stage}; shift 2 ;;
    --smoke) SMOKE=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$TARGET" != "mixtral-8x7b" ]]; then
  echo "target must be mixtral-8x7b" >&2
  exit 2
fi
if [[ -n "$STAGE" && -n "$FROM" ]]; then
  echo "use only one of --stage or --from" >&2
  exit 2
fi

ROOT=${SLURM_SUBMIT_DIR:-$(pwd)}
CACHE_ROOT=${CACHE_ROOT:-/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache}
DATASET_FILE=${DATASET_FILE:-$CACHE_ROOT/mixtral-8x7b/dataset/09292024_mixtral_15k_mintoken2_v1.pkl}
MODEL_DIR=${MODEL_DIR:-$CACHE_ROOT/mixtral-8x7b/model}
UV_CACHE_DIR=${UV_CACHE_DIR:-$CACHE_ROOT/uv}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/$TARGET/out}
if ((SMOKE)); then
  OUTPUT_DIR="$ROOT/$TARGET/smoke/out"
fi
export CACHE_ROOT DATASET_FILE MODEL_DIR UV_CACHE_DIR OUTPUT_DIR
export UV_EXCLUDE_NEWER=2026-11-10
export HF_HOME="$UV_CACHE_DIR/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NLTK_DATA="$UV_CACHE_DIR/nltk"
export TOKENIZERS_PARALLELISM=false

WORK_ROOT="$ROOT/$TARGET/work"
if ((SMOKE)); then
  WORK_ROOT="$ROOT/$TARGET/smoke/work"
fi
VENV="$WORK_ROOT/.venv"
SRC="$WORK_ROOT/repo/language/mixtral-8x7b"
LOGDIR="$OUTPUT_DIR"
mkdir -p "$LOGDIR" "$WORK_ROOT"

# MXEval executes generated JavaScript, Ruby, and TypeScript programs.  Load the
# site runtimes explicitly because batch shells do not inherit interactive
# module selections.  Node 24 includes a network-free TypeScript transformer;
# expose it through the `npx tsc` interface expected by MXEval.
source /etc/profile.d/modules.sh
module load nodejs/24.22.1 ruby/3.4.3
RUNTIME_BIN="$WORK_ROOT/runtime-bin"
mkdir -p "$RUNTIME_BIN"
python3 - "$RUNTIME_BIN" <<'PY'
from pathlib import Path
import os
import sys

runtime = Path(sys.argv[1])
(runtime / "npx").write_text("""#!/usr/bin/env bash
set -euo pipefail
[[ ${1:-} == tsc ]] || { echo "the offline npx shim only supports tsc" >&2; exit 1; }
shift
exec node "$(dirname "$0")/tsc-shim.cjs" "$@"
""")
os.chmod(runtime / "npx", 0o755)
(runtime / "tsc-shim.cjs").write_text(r"""const fs = require('node:fs');
const path = require('node:path');
const { stripTypeScriptTypes } = require('node:module');
let input = process.argv[2];
if (!input) process.exit(1);
if (!input.endsWith('.ts')) input += '.ts';
try {
  const source = fs.readFileSync(input, 'utf8');
  const output = stripTypeScriptTypes(source, { mode: 'transform' });
  fs.writeFileSync(input.slice(0, -3) + '.js', output);
  // MXEval 1.0 treats TypeScript's diagnostic return code 2 as compiled.
  process.exit(2);
} catch (error) {
  console.error(String(error));
  process.exit(1);
}
""")
lodash = runtime / "node_modules" / "lodash"
lodash.mkdir(parents=True, exist_ok=True)
(lodash / "index.js").write_text("""const { isDeepStrictEqual } = require('node:util');
module.exports = { isEqual: (left, right) => isDeepStrictEqual(left, right) };
""")
PY
export PATH="$RUNTIME_BIN:$PATH"
export NODE_PATH="$RUNTIME_BIN/node_modules${NODE_PATH:+:$NODE_PATH}"

stages=(environment prepare run evaluate)
stage_index() {
  local needle=$1 i
  for i in "${!stages[@]}"; do
    [[ "${stages[$i]}" == "$needle" ]] && { echo "$i"; return; }
  done
  echo "unknown stage: $needle" >&2
  exit 2
}

if [[ -n "$FROM" ]]; then
  start=$(stage_index "$FROM")
  for ((i=start; i<${#stages[@]}; i++)); do
    rm -f "$WORK_ROOT/.${stages[$i]}.done"
  done
  if ((start <= 2)); then
    rm -f "$OUTPUT_DIR/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_detail.txt" "$OUTPUT_DIR/accuracy.txt"
  elif ((start == 3)); then
    rm -f "$OUTPUT_DIR/accuracy.txt"
  fi
fi

want_stage() {
  local current=$1
  if [[ -n "$STAGE" ]]; then
    [[ "$current" == "$STAGE" ]]
  elif [[ -n "$FROM" ]]; then
    [[ $(stage_index "$current") -ge $(stage_index "$FROM") ]]
  else
    return 0
  fi
}

run_environment() {
  [[ -f "$WORK_ROOT/.environment.done" ]] && return
  {
    echo "environment stage start: $(date --iso-8601=seconds)"
    rm -rf "$VENV"
    uv venv --python 3.11 "$VENV"
    uv pip install --python "$VENV/bin/python" --offline \
      torch==2.5.1 transformers==4.46.2 pandas==2.2.3 evaluate==0.4.3 \
      nltk==3.8.1 rouge-score==0.1.2 sentencepiece==0.2.0 accelerate==1.2.1 \
      pybind11==2.10.4 absl-py==1.4.0 datasets setuptools==80.10.2
    "$VENV/bin/python" - "$UV_CACHE_DIR/pip/wheels/ea/eb/f7/26ab782797e2aa11ea5359412cf6c2316827488a75eeeb6132/mxeval-1.0-py3-none-any.whl" <<'PY'
import pathlib
import sys
import sysconfig
import zipfile

wheel = pathlib.Path(sys.argv[1])
destination = pathlib.Path(sysconfig.get_paths()["purelib"])
with zipfile.ZipFile(wheel) as archive:
    members = [name for name in archive.namelist() if name.startswith("mxeval/")]
    archive.extractall(destination, members)
print(f"installed {len(members)} MXEval package files from {wheel}")
PY
    VLLM_WHEEL="$WORK_ROOT/vllm-0.7.3-cp38-abi3-manylinux1_x86_64.whl"
    VLLM_TREE=$(readlink -f "$UV_CACHE_DIR/wheels-v7/pypi/vllm/0.7.3-cp38-abi3-manylinux1_x86_64")
    (cd "$VLLM_TREE" && zip -0 -qrFS "$VLLM_WHEEL" .)
    DATASETS_WHEEL="$WORK_ROOT/datasets-3.6.0-py3-none-any.whl"
    DATASETS_TREE=$(readlink -f "$UV_CACHE_DIR/wheels-v7/pypi/datasets/3.6.0-py3-none-any")
    (cd "$DATASETS_TREE" && zip -0 -qrFS "$DATASETS_WHEEL" .)
    PYARROW_WHEEL="$WORK_ROOT/pyarrow-15.0.2-cp311-cp311-manylinux_2_28_x86_64.whl"
    PYARROW_TREE=$(readlink -f "$UV_CACHE_DIR/wheels-v7/pypi/pyarrow/15.0.2-cp311-cp311-manylinux_2_28_x86_64")
    (cd "$PYARROW_TREE" && zip -0 -qrFS "$PYARROW_WHEEL" .)
    uv pip install --python "$VENV/bin/python" --offline \
      "$VLLM_WHEEL" "$DATASETS_WHEEL" "$PYARROW_WHEEL" \
      transformers==4.48.3 numpy==1.26.4
    uv pip install --python "$VENV/bin/python" --offline "$ROOT/repo/loadgen"
    uv pip list --python "$VENV/bin/python"
    echo "environment stage end: $(date --iso-8601=seconds)"
  } 2>&1 | tee "$LOGDIR/build.log"
  touch "$WORK_ROOT/.environment.done"
}

run_prepare() {
  [[ -f "$WORK_ROOT/.prepare.done" ]] && return
  {
    echo "prepare stage start: $(date --iso-8601=seconds)"
    test -r "$DATASET_FILE"
    test -r "$MODEL_DIR/config.json"
    rm -rf "$WORK_ROOT/repo"
    cp -a "$ROOT/repo" "$WORK_ROOT/repo"
    "$VENV/bin/python" - "$SRC/SUT.py" "$SRC/dataset.py" <<'PY'
from pathlib import Path
import sys

sut_path, dataset_path = map(Path, sys.argv[1:])
s = sut_path.read_text()
s = s.replace(
    "from transformers.generation.streamers import BaseStreamer\n",
    "from transformers.generation.streamers import BaseStreamer\nfrom vllm import LLM, SamplingParams\n",
    1,
)
anchor = '        self.model_path = model_path or "mistralai/Mixtral-8x7B-Instruct-v0.1"\n'
diagnostic = '''        print("torch cuda: " + str(torch.cuda.is_available()) + " " +
              repr([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]),
              flush=True)
'''
if anchor not in s:
    raise SystemExit("expected diagnostic insertion point not found")
s = s.replace(anchor, anchor + diagnostic, 1)
begin = s.index("    def process_queries(self):\n")
end = s.index("    def get_sut(self):\n", begin)
replacement = '''    def process_queries(self):
        """Generate greedy responses with two-way tensor parallelism."""
        while True:
            qitem = self.query_queue.get()
            if qitem is None:
                break
            query_ids = [q.index for q in qitem]
            batch_texts = [self.data_object.input_texts[q.index] for q in qitem]
            input_dataset = [self.data_object.dataset_names[q.index] for q in qitem]
            tik1 = time.time()
            outputs = self.model.generate(
                batch_texts, self.sampling_params, use_tqdm=False)
            tik2 = time.time()
            processed_output = []
            for generated, dataset_name in zip(outputs, input_dataset):
                tokens = np.asarray(generated.outputs[0].token_ids, dtype=np.int32)
                tokens = self.data_object.remove_trailing_twos(tokens)
                if dataset_name == "MBXP":
                    tokens = self.data_object.mbxp_stop(tokens)
                processed_output.append(tokens)
            fname = f"q{query_ids[0]}_{query_ids[-1]}_n{len(query_ids)}"
            with open(f"run_outputs/{fname}.pkl", "wb") as handle:
                pickle.dump({"query_ids": query_ids, "outputs": processed_output}, handle)
            for query, tokens in zip(qitem, processed_output):
                response_array = array.array("B", tokens.tobytes())
                address, size = response_array.buffer_info()
                lg.QuerySamplesComplete([
                    lg.QuerySampleResponse(query.id, address, size, len(tokens))])
            tok = time.time()
            with self.sample_counter_lock:
                self.sample_counter += len(qitem)
                print(f"Samples run: {self.sample_counter}")
                print(f"\\tInference time: {tik2 - tik1}")
                print(f"\\tPostprocess time: {tok - tik2}")
                print(f"\\t==== Total time: {tok - tik1}")

    def load_model(self):
        self.model = LLM(
            model=self.model_path,
            tensor_parallel_size=2,
            dtype="float16",
            trust_remote_code=True,
            max_model_len=2048,
            gpu_memory_utilization=0.90,
        )
        self.sampling_params = SamplingParams(
            n=1, min_tokens=2, max_tokens=1024,
            temperature=0.0, top_p=1.0,
        )
        self.tokenizer = self.model.get_tokenizer()
        print("Loaded vLLM tensor-parallel model and tokenizer")

'''
s = s[:begin] + replacement + s[end:]
sut_path.write_text(s)

d = dataset_path.read_text()
old = '        output_seq = np.stack(aux_seq)\n'
new = '        output_seq = aux_seq\n'
if old not in d:
    raise SystemExit("expected batching source fragment not found")
d = d.replace(old, new, 1)
d = d.replace(').to(self.device)\n            attn_mask', ')\n            attn_mask', 1)
dataset_path.write_text(d)
PY
    if ((SMOKE)); then
      "$VENV/bin/python" - "$DATASET_FILE" "$WORK_ROOT/smoke.pkl" "${SMOKE_COUNT:-8}" <<'PY'
import pandas as pd
import sys

source, destination, requested = sys.argv[1:]
requested = int(requested)
d = pd.read_pickle(source)
indices = []
indices.append(d.index[d.dataset.eq("OpenOrca")][0])
indices.append(d.index[d.dataset.eq("GSM8K")][0])
for language in ("cpp", "python", "php", "javascript", "ruby", "typescript"):
    matches = d.index[d.dataset.eq("MBXP") & d.id.str.startswith(language + "_")]
    if len(matches) == 0:
        raise SystemExit(f"no smoke example for MBXP language {language}")
    indices.append(matches[0])
if requested < len(indices):
    raise SystemExit(f"SMOKE_COUNT must be at least {len(indices)}")
remaining = d.drop(index=indices).sample(n=requested - len(indices), random_state=20261130)
indices.extend(remaining.index.tolist())
d.loc[indices].reset_index(drop=True).to_pickle(destination)
print(d.shape, d.dataset.value_counts().to_dict())
print("smoke rows", indices)
PY
    fi
    (cd "$MODEL_DIR" && md5sum -c mixtral-8x7b-model-checkpoint.md5)
    sha256sum "$DATASET_FILE"
    echo "prepare stage end: $(date --iso-8601=seconds)"
  } 2>&1 | tee "$LOGDIR/prepare.log"
  touch "$WORK_ROOT/.prepare.done"
}

run_model() {
  [[ -f "$WORK_ROOT/.run.done" ]] && return
  local run_dataset="$DATASET_FILE"
  local count=15000
  local batch_size=${BATCH_SIZE:-256}
  if ((SMOKE)); then
    run_dataset="$WORK_ROOT/smoke.pkl"
    count=$("$VENV/bin/python" -c 'import pandas as pd,sys; print(len(pd.read_pickle(sys.argv[1])))' "$run_dataset")
    batch_size=${BATCH_SIZE:-8}
  fi
  rm -rf "$WORK_ROOT/loadgen-logs" "$SRC/run_outputs"
  mkdir -p "$WORK_ROOT/loadgen-logs" "$SRC/run_outputs"
  {
    echo "run stage start: $(date --iso-8601=seconds)"
    echo "batch_size: $batch_size samples: $count"
    cd "$SRC"
    "$VENV/bin/python" -u main.py --scenario Offline --accuracy \
      --model-path "$MODEL_DIR" \
      --user-conf user.conf \
      --total-sample-count "$count" \
      --dataset-path "$run_dataset" \
      --output-log-dir "$WORK_ROOT/loadgen-logs" \
      --dtype float16 \
      --device cuda:0 \
      --batch-size "$batch_size"
    echo "run stage end: $(date --iso-8601=seconds)"
  } 2>&1 | tee "$LOGDIR/run.log"
  cp "$WORK_ROOT/loadgen-logs/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_accuracy.json"
  cp "$WORK_ROOT/loadgen-logs/mlperf_log_detail.txt" "$OUTPUT_DIR/mlperf_log_detail.txt"
  touch "$WORK_ROOT/.run.done"
}

run_evaluate() {
  [[ -f "$WORK_ROOT/.evaluate.done" ]] && return
  local eval_dataset="$DATASET_FILE"
  ((SMOKE)) && eval_dataset="$WORK_ROOT/smoke.pkl"
  {
    echo "evaluate stage start: $(date --iso-8601=seconds)"
    echo "javascript runtime: $(node --version)"
    echo "ruby runtime: $(ruby --version)"
    echo "typescript transpiler: node:module.stripTypeScriptTypes"
    if ! command -v php >/dev/null; then
      echo "php runtime: unavailable"
    fi
    cd "$SRC"
    "$VENV/bin/python" -u evaluate-accuracy.py \
      --checkpoint-path "$MODEL_DIR" \
      --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
      --dataset-file "$eval_dataset" \
      --n_workers 8 \
      --dtype int32
    echo "evaluate stage end: $(date --iso-8601=seconds)"
  } 2>&1 | tee "$LOGDIR/evaluator.log" "$OUTPUT_DIR/accuracy.txt"
  touch "$WORK_ROOT/.evaluate.done"
}

for current in "${stages[@]}"; do
  if want_stage "$current"; then
    case "$current" in
      environment) run_environment ;;
      prepare) run_prepare ;;
      run) run_model ;;
      evaluate) run_evaluate ;;
    esac
  fi
done
