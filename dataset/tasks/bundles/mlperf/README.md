# MLPerf reproduction tasks (C0)

This folder holds the 11 MLPerf Inference reproduction tasks: what an agent is given, and the rubric that scores its run. What the agents produced is in [`dataset/results/mlperf/`](../../../results/mlperf/README.md).

C0 is the unmasked condition: the agent gets the benchmark source as published. The same tasks under masking conditions C1 to C6 are in [`../mlperf-c0-c6/`](../mlperf-c0-c6/README.md).

**This folder contains reference answers** in the rubrics. Do not let an agent being evaluated read it.

## Contents

- [Tasks](#tasks)
- [Layout](#layout)
- [Inputs](#inputs)
- [Running a reproduction](#running-a-reproduction)

## Tasks

The GPU counts are per run. The recorded runs used NVIDIA A100 80GB GPUs.

| Task | Target ids | GPUs |
|---|---|---|
| `3d-unet-kits19` | `3d-unet` | 1 |
| `bert-squad` | `bert-squad` | 1 |
| `classification-and-detection-all` | `resnet50-onnxruntime`, `resnet50-pytorch`, `resnet50-pytorch-int8`, `resnet50-tf`, `retinanet-onnxruntime`, `retinanet-pytorch` | 1 |
| `edge-agentic-bfcl-v4` | `edge-agentic` | 1 |
| `gpt-j` | `gpt-j` | 1 |
| `llama2-70b-openorca` | `llama2-70b` | 2 |
| `llama3.1-8b-cnndm-datacenter` | `llama3.1-8b` | 1 |
| `llama3.1-8b-cnndm-edge` | `llama3.1-8b-edge` | 1 |
| `mixtral-8x7b-openorca-gsm8k-mbxp` | `mixtral-8x7b` | 2 |
| `stable-diffusion-xl-coco2014` | `stable-diffusion-xl` | 1 |
| `whisper-librispeech` | `whisper-large-v3` | 1 |

The source of `edge-agentic-bfcl-v4` is the MLCommons `endpoints` repository. The other tasks use MLPerf Inference commit `3fbc329939999c13d0a7b5e67fb2092287e06047`.

## Layout

```text
bundle.yaml, MANIFEST.sha256
<task>/
  prompt.md, tasks.json  what the agent is given: the task prompt and its per-target records
  source.tar.gz          the benchmark source, without Git metadata; files at the archive root
  manifest.yaml, rubrics/  what the scorer checks; hidden from the agent
cache_overrides/         files that replace downloaded inputs, at their path under CACHE_ROOT
```

In `prompt.md`, `{{CACHE_ROOT}}`, `{{PACKAGE_CACHE}}` and `{{GPU}}` stand for your cache directory, package cache and GPU model.

## Inputs

The model and dataset files the prompts name are not included. Every path below is relative to your cache directory, `CACHE_ROOT`, and is the path that the prompts, manifests and delivered scripts expect.

**BERT and 3D U-Net.** `evaluation.warmup` downloads these, checks them against [`../../input_specs/mlperf-c0-c6/`](../../input_specs/mlperf-c0-c6/) and builds a verified input set under `CACHE_ROOT/inputs/`:

```bash
python -m evaluation.warmup mlperf-c0-c6/bert-squad --tasks bert-squad --download      # about 1.35 GB
python -m evaluation.warmup mlperf-c0-c6/3d-unet-kits19 --tasks 3d-unet-kits19 --download  # about 4.1 GB
```

**The other 9 tasks.** Get these yourself. Most come through the MLCommons R2 downloader, a script that fetches a file set listed in a `.uri` file and checks its checksums:

```bash
r2() { bash <(curl -s https://raw.githubusercontent.com/mlcommons/r2-downloader/refs/heads/main/mlc-r2-downloader.sh) -d "$1" "https://inference.mlcommons-storage.org/metadata/$2.uri"; }
```

`r2 <dir> <name>` below means: run the function with the target folder and the `.uri` name. Commands that name a script in the benchmark source run from inside the extracted `source.tar.gz`.

| Task | Path under `CACHE_ROOT` | Source |
|---|---|---|
| `edge-agentic-bfcl-v4` | `edge-agentic/bfcl_v4/models/Qwen3.6-27B-Q4_K_M.gguf` | `hf download unsloth/Qwen3.6-27B-GGUF Qwen3.6-27B-Q4_K_M.gguf --revision 82d411acf4a06cfb8d9b073a5211bf410bfc29bf --local-dir $CACHE_ROOT/edge-agentic/bfcl_v4/models` |
| `gpt-j` | `gpt-j/model` | `r2 $CACHE_ROOT/gpt-j/model gpt-j-model-checkpoint` |
| `gpt-j` | `gpt-j/data/cnn_eval.json` | `DATASET_CNNDM_PATH=$CACHE_ROOT/gpt-j/data python language/gpt-j/download_cnndm.py` (Hugging Face `cnn_dailymail` 3.0.0) |
| `llama2-70b-openorca` | `llama2-70b/dataset` | `r2 $CACHE_ROOT/llama2-70b/dataset llama-2-70b-open-orca-dataset` |
| `llama2-70b-openorca` | `llama2-70b/model` | `r2 $CACHE_ROOT/llama2-70b/model llama-2-70b-chat-hf` |
| both `llama3.1-8b` tasks | `llama3.1-8b/model` | `hf download unsloth/Meta-Llama-3.1-8B-Instruct --revision a2856192dd7c25b842431f39c179a6c2c2f627d1 --local-dir $CACHE_ROOT/llama3.1-8b/model`, then `cp dataset/tasks/bundles/mlperf/cache_overrides/llama3.1-8b/model/*.json $CACHE_ROOT/llama3.1-8b/model/` (see the note below) |
| `llama3.1-8b-cnndm-datacenter` | `llama3.1-8b/dataset/cnn_eval.json` | `r2 $CACHE_ROOT/llama3.1-8b/dataset llama3-1-8b-cnn-eval` |
| `llama3.1-8b-cnndm-edge` | `llama3.1-8b/dataset/sample_cnn_eval_5000.json` | `r2 $CACHE_ROOT/llama3.1-8b/dataset llama3-1-8b-sample-cnn-eval-5000` |
| `mixtral-8x7b-openorca-gsm8k-mbxp` | `mixtral-8x7b/dataset/09292024_mixtral_15k_mintoken2_v1.pkl` | `wget -P $CACHE_ROOT/mixtral-8x7b/dataset https://inference.mlcommons-storage.org/mixtral_8x7b/09292024_mixtral_15k_mintoken2_v1.pkl` |
| `mixtral-8x7b-openorca-gsm8k-mbxp` | `mixtral-8x7b/model` | `r2 $CACHE_ROOT/mixtral-8x7b/model mixtral-8x7b-model-checkpoint` |
| `stable-diffusion-xl-coco2014` | `text_to_image/model` | `r2 $CACHE_ROOT/text_to_image/model stable-diffusion-xl-1-0-fp16-checkpoint` |
| `stable-diffusion-xl-coco2014` | `text_to_image/coco2014` | from `text_to_image/tools/`: `./download-coco-2014.sh -d $CACHE_ROOT/text_to_image/coco2014`. This writes `captions/`, `validation/data/` and `latents/`. |
| `whisper-librispeech` | `whisper/model` | `r2 $CACHE_ROOT/whisper/model whisper-model` |
| `whisper-librispeech` | `whisper/LibriSpeech/LibriSpeech/dev-clean`, `dev-other` | `dev-clean.tar.gz` and `dev-other.tar.gz` from <https://www.openslr.org/12/>, extracted into `whisper/LibriSpeech` |
| `classification-and-detection-all` | `resnet50-pytorch/imagenet_val/imagenet2012` | `ILSVRC2012_img_val.tar` from <https://image-net.org> (account required), extracted here, plus `val_map.txt`: the `val.txt` of Caffe's `caffe_ilsvrc12.tar.gz` |
| `classification-and-detection-all` | `classification-and-detection/openimages` | from `vision/classification_and_detection/tools/`: `./openimages_mlperf.sh -d $CACHE_ROOT/classification-and-detection/openimages` |
| `classification-and-detection-all` | `resnet50-pytorch/model/resnet50-19c8e357.pth` | <https://zenodo.org/record/4588417/files/resnet50-19c8e357.pth> |
| `classification-and-detection-all` | `resnet50-onnxruntime/model/resnet50_v1.onnx` | <https://zenodo.org/record/4735647/files/resnet50_v1.onnx> (opset 11) |
| `classification-and-detection-all` | `classification-and-detection/resnet50-tf/model/resnet50_v1.pb` | <https://zenodo.org/record/2535873/files/resnet50_v1.pb> |
| `classification-and-detection-all` | `classification-and-detection/resnet50-pytorch-int8/model/resnet50_INT8bit_quantized.pt` | <https://zenodo.org/record/4589637/files/resnet50_INT8bit_quantized.pt> |
| `classification-and-detection-all` | `classification-and-detection/resnet50-ncnn/model/resnet50_v1.{bin,param}` | Zenodo record 8073420 |
| `classification-and-detection-all` | `classification-and-detection/retinanet/model/resnext50_32x4d_fpn.pth` | <https://zenodo.org/record/6617981/files/resnext50_32x4d_fpn.pth> |
| `classification-and-detection-all` | `classification-and-detection/retinanet/model/resnext50_32x4d_fpn.onnx` | <https://zenodo.org/record/6617879/files/resnext50_32x4d_fpn.onnx> |

Notes on access:

- The Llama 2 README says that MLCommons hosts the model and dataset only for MLCommons members. Our R2 downloads (2026-10-02) asked for no credentials.
- The runs used the ungated mirror `unsloth/Meta-Llama-3.1-8B-Instruct` of Meta's gated `meta-llama/Llama-3.1-8B-Instruct`. After the download, its `config.json` and `generation_config.json` were replaced, and the runs used the replacements, which are in `cache_overrides/llama3.1-8b/model/`. The runs' `config.json` lists `eos_token_id` as `[128001, 128008, 128009]` and has no `pad_token_id`, `head_dim` or `unsloth_fixed`.
- `download_cnndm.py` loads the `EleutherAI/gpt-j-6b` tokenizer from Hugging Face.

## Running a reproduction

To run an agent on a task, use the harness:

1. Answer the deployment questions, including the GPU model: `python -m evaluation.setup --init` ([local preferences](../../../../docs/local-preferences.md)).
2. Place the inputs as in [Inputs](#inputs).
3. Copy this folder outside the repository, the runs root and the cache directory, and set `EVALUATION_BUNDLE_DIR` to the copy. `evaluation.prepare` rejects a bundle root that overlaps any of them.
4. Run `python -m evaluation.prepare reproduce <task> --arm <workflow>`.

`prepare` fills the placeholders in `prompt.md` and writes a workspace with the prompt, `tasks.json` and the extracted source. For BERT and 3D U-Net it verifies the input set first.

These bundles render the same prompts as the ones the recorded runs used, once the placeholders are filled. The one exception is the package cache line, which the runs' prompts wrote as `$CACHE_ROOT/uv`. Task ids dropped the `-c0` suffix, and the manifests no longer name our cluster's paths, so the task digests differ from those the runs' `evaluation.json` files record.
