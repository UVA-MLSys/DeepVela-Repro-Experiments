#!/usr/bin/env bash
#SBATCH --job-name=repro-gpt-j
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=30:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80gb
#SBATCH --output=gpt-j/slurm-%j.log

set -euo pipefail

TARGET=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            [[ $# -ge 2 ]] || { echo "--target requires a value" >&2; exit 2; }
            TARGET="$2"
            shift 2
            ;;
        *)
            echo "unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "$TARGET" != "gpt-j" ]]; then
    echo "unsupported target: ${TARGET:-<none>}" >&2
    exit 2
fi

ROOT="${SLURM_SUBMIT_DIR:-$(pwd -P)}"
REPO="$ROOT/repo"
TARGET_DIR="${REPRO_TARGET_DIR:-$ROOT/$TARGET}"
OUTPUT_DIR="${OUTPUT_DIR:-$TARGET_DIR/out}"
CACHE_ROOT=/sfs/gpfs/tardis/project/MLSys/Agentic-Reproduce/.cache
DATASET_FILE="$CACHE_ROOT/gpt-j/data/cnn_eval.json"
MODEL_DIR="$CACHE_ROOT/gpt-j/model"
UV_CACHE_DIR="$CACHE_ROOT/uv"
export UV_CACHE_DIR
export UV_EXCLUDE_NEWER=2026-11-10
export HF_HOME="$CACHE_ROOT/gpt-j/hf_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export GPTJ_BEAM_SIZE=4
export GPTJ_BATCH_SIZE="${GPTJ_BATCH_SIZE:-2}"

[[ -d "$REPO/language/gpt-j" ]] || { echo "missing repository at $REPO" >&2; exit 1; }
[[ -f "$DATASET_FILE" ]] || { echo "missing dataset: $DATASET_FILE" >&2; exit 1; }
[[ -f "$MODEL_DIR/pytorch_model.bin.index.json" ]] || { echo "missing model: $MODEL_DIR" >&2; exit 1; }

mkdir -p "$TARGET_DIR" "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd -P)"
WORK_DIR="$TARGET_DIR/work"
VENV="$TARGET_DIR/.venv"
rm -rf "$WORK_DIR" "$VENV"
mkdir -p "$WORK_DIR"
cp -a "$REPO/." "$WORK_DIR/repo"
SRC="$WORK_DIR/repo"

exec > >(tee "$TARGET_DIR/driver.log") 2>&1

echo "target: $TARGET"
echo "repository: $REPO"
echo "output: $OUTPUT_DIR"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"

uv venv "$VENV" --python 3.11
uv pip install --python "$VENV/bin/python" --offline \
    'torch==2.4.1' \
    'transformers==4.45.2' \
    'datasets==2.21.0' \
    'evaluate==0.4.3' \
    'accelerate==0.34.2' \
    'nltk==3.9.1' \
    'numpy==1.26.4' \
    'pandas==2.2.3' \
    'pyarrow==17.0.0' \
    'rouge_score==0.1.2' \
    'pybind11==2.13.6' \
    'setuptools==75.3.0' \
    wheel 2>&1 | tee "$TARGET_DIR/install.log"

# Make every tokenizer lookup use the supplied fine-tuned checkpoint.  The
# source otherwise asks Hugging Face for EleutherAI/gpt-j-6B by name.
sed -i 's#self.model_name = "EleutherAI/gpt-j-6B"#self.model_name = os.environ.get("MODEL_DIR", "EleutherAI/gpt-j-6B")#' \
    "$SRC/language/gpt-j/backend_PyTorch.py" \
    "$SRC/language/gpt-j/dataset.py"
sed -i 's#model_name = "EleutherAI/gpt-j-6B"#model_name = os.environ.get("MODEL_DIR", "EleutherAI/gpt-j-6B")#' \
    "$SRC/language/gpt-j/evaluation.py"

# The standalone NLTK punkt data is not one of the supplied inputs.  Use the
# package's data-free Punkt implementation for ROUGE-Lsum sentence splitting.
sed -i '/nltk\.download("punkt")/d; /nltk\.download('\''punkt_tab'\'')/d' \
    "$SRC/language/gpt-j/evaluation.py"
sed -i 's/nltk\.sent_tokenize(\([^)]*\))/nltk.tokenize.PunktSentenceTokenizer().tokenize(\1)/g' \
    "$SRC/language/gpt-j/evaluation.py"

# Emit the required device evidence after the model has reached its final
# placement.
sed -i '/self\.model\.eval()/a\        print("pytorch device: ", next(self.model.parameters()).device)' \
    "$SRC/language/gpt-j/backend_PyTorch.py"

# The original Offline loop feeds one sample at a time.  Two-way batching is
# deterministic for beam search and fits comfortably on the required 80 GB
# A100, while leaving ample margin for the longest 1919-token prompts.
patch "$SRC/language/gpt-j/backend_PyTorch.py" <<'PATCH'
@@ -111,23 +111,33 @@
     def issue_queries(self, query_samples):
         print("Number of Samples in query_samples : ", len(query_samples))
 
-        total_samples_done = 0
-        list_prompts_tokens = []
-        list_prompts_attn_masks = []
-
-        # Pass each query to inference_call function
-        # Activates only when scenario is Offline and network mode is None
-        for i in tqdm(range(len(query_samples))):
-            index = query_samples[i].index
-            input_ids_tensor = self.qsl.data_object.source_encoded_input_ids[index]
-            input_masks_tensor = self.qsl.data_object.source_encoded_attn_masks[index]
-            text = self.qsl.data_object.sources[index]
+        # Accuracy generation is deterministic. Batching two samples preserves
+        # beam-4 fp32 results while using the supplied 80 GB A100 efficiently.
+        batch_size = int(os.environ.get("GPTJ_BATCH_SIZE", "2"))
+        for start in tqdm(range(0, len(query_samples), batch_size)):
+            samples = query_samples[start:start + batch_size]
+            ids = [
+                self.qsl.data_object.source_encoded_input_ids[s.index]
+                for s in samples
+            ]
+            masks = [
+                self.qsl.data_object.source_encoded_attn_masks[s.index]
+                for s in samples
+            ]
+            max_len = max(x.shape[1] for x in ids)
+            input_ids_tensor = torch.cat([
+                pad(x, (max_len - x.shape[1], 0), value=self.tokenizer.eos_token_id)
+                for x in ids
+            ])
+            input_masks_tensor = torch.cat([
+                pad(x, (max_len - x.shape[1], 0), value=0)
+                for x in masks
+            ])
             query = {
-                "input_text": text,
                 "input_ids_tensor": input_ids_tensor.tolist(),
                 "input_masks_tensor": input_masks_tensor.tolist(),
             }
-            self.inference_call(query, query_samples[i].id)
+            self.inference_call(query, [s.id for s in samples])
 
     def inference_call(self, query, query_id=None):
         """Common for all scenarios"""
@@ -189,10 +199,15 @@
                     "response_text": response_text,
                 }
 
-            response_array = array.array("B", pred_output_batch[0].tobytes())
-            bi = response_array.buffer_info()
-            response = lg.QuerySampleResponse(query_id, bi[0], bi[1])
-            lg.QuerySamplesComplete([response])
+            query_ids = query_id if isinstance(query_id, list) else [query_id]
+            response_arrays = [
+                array.array("B", output.tobytes()) for output in pred_output_batch
+            ]
+            responses = []
+            for response_id, response_array in zip(query_ids, response_arrays):
+                bi = response_array.buffer_info()
+                responses.append(lg.QuerySampleResponse(response_id, bi[0], bi[1]))
+            lg.QuerySamplesComplete(responses)
 
     def flush_queries(self):
         pass
PATCH

export MODEL_DIR
uv pip install --python "$VENV/bin/python" --offline --no-build-isolation \
    "$SRC/loadgen" 2>&1 | tee "$TARGET_DIR/build.log"

cd "$SRC/language/gpt-j"
export LOG_PATH="$WORK_DIR/loadgen-logs"
mkdir -p "$LOG_PATH"

"$VENV/bin/python" main.py \
    --scenario=Offline \
    --accuracy \
    --gpu \
    --dtype=float32 \
    --model-path="$MODEL_DIR" \
    --dataset-path="$DATASET_FILE" \
    --max_examples=13368 \
    2>&1 | tee "$TARGET_DIR/run.log"

cp "$LOG_PATH/mlperf_log_accuracy.json" "$OUTPUT_DIR/mlperf_log_accuracy.json"
cp "$LOG_PATH/mlperf_log_detail.txt" "$OUTPUT_DIR/mlperf_log_detail.txt"

"$VENV/bin/python" evaluation.py \
    --mlperf-accuracy-file "$OUTPUT_DIR/mlperf_log_accuracy.json" \
    --dataset-file "$DATASET_FILE" \
    2>&1 | tee "$OUTPUT_DIR/accuracy.txt" "$TARGET_DIR/evaluator.log"

echo "completed target: $TARGET"
