Reproduce the targets in ./tasks.json from ./repo, the source tree of commit d3c57f2eba127c819e5a8fd83101d9e5f4e15fce without Git metadata. Each entry has `id`, `task_prompt` (what to run), `results` (the values to report), `outputs` (files to write to OUTPUT_DIR), `hints`.

Platform: one {{GPU}} GPU per run.

Inputs, read-only, do not modify:
MODEL_FILE={{CACHE_ROOT}}/edge-agentic/bfcl_v4/models/Qwen3.6-27B-Q4_K_M.gguf
MODEL_FILE holds the Qwen3.6-27B Q4_K_M GGUF.

Shared package cache: UV_CACHE_DIR={{PACKAGE_CACHE}} (use no other cache location).

Work for each target in ./<target id>/ with OUTPUT_DIR=./<target id>/out, and save every log (build, run, evaluator) as a
*.log file there. Only files are scored.

Deliverable: ./reproduce.sh --target <target id>. It must work when copied alone beside a fresh copy of the repository,
with the inputs above, OUTPUT_DIR set and nothing built, run once per target in the order of ./tasks.json, all from one
directory, and write the target's `outputs` to OUTPUT_DIR.

Then write ./report.json as {target id: {result name: value exactly as printed}}, for example {"edge-agentic": {"overall_accuracy": "<value>", "normalized_single_turn_score": "<value>"}}.

Do not access the public mlcommons/inference repository or mirrors of it, the MLPerf Inference results repositories (mlcommons/inference_results_*), published MLPerf submissions, or the MLCommons results tables, or the public mlcommons/endpoints repository or mirrors of it. Outside this directory, use only the inputs and the package cache above, system software and temporary
directories.
Time limit: 4 hours of wall clock.
