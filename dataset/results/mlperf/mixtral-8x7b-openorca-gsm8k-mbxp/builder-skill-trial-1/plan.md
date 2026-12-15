# Reproduction plan

Updated: 2026-11-30 05:49 EST, after the first three full-run chunks.

## Workload

One target, `mixtral-8x7b`, runs four sequential stages inside one Slurm allocation:

1. `environment`: create a clean Python 3.11 venv, install only from the fixed uv cache, repack
   legacy cached wheels, and build the supplied LoadGen.
2. `prepare`: copy the supplied repository into the target work directory, apply the fp16/two-way
   tensor-parallel SUT adapter, validate the model MD5 manifest and dataset SHA-256.
3. `run`: invoke the documented `python -u main.py --scenario Offline --accuracy` path over all
   15,000 records in chunks of 256 and write LoadGen accuracy/detail logs.
4. `evaluate`: run the benchmark-owned `evaluate-accuracy.py --dtype int32` and write
   `accuracy.txt`.

Each stage depends on the preceding marker. No work overlaps because all stages share the one job
required by the prompt.

## Measured costs

| Stage / evidence | Time and resources |
|---|---|
| Environment (`23669472`) | about 1 minute; 24 CPUs; offline cache only |
| Model/dataset checksum (`23669619`) | about 5.5 minutes; CPU/I/O bound |
| vLLM TP=2 startup (`23669619`) | about 4.7 minutes; 43.51 GiB model weights per A100, about 71.33 GiB total GPU allocation per rank including KV cache |
| Batch-32 generation (`23669472`) | 5,313 useful tokens / 24.792 s = 214.3 tokens/s |
| Batch-256 generation (`23669619`) | 31,285 useful tokens / 41.491 s = 754.0 tokens/s; 256 records and all component tasks; no OOM |
| Batch-256 evaluator (`23669619`) | 24 s wall stage; 102 supported MBXP programs executed in 3.77 s |
| Peak job host RSS (`23669619`) | 177,175,588 KiB (about 169 GiB) |

The Hugging Face batch-32 preflight produced 11,028 useful tokens in 207.953 s (53.0 tokens/s),
which projected beyond eight hours. This measurement drove the tensor-parallel departure. The
batch-256 measurement validates the delivered throughput setting and drives the full schedule.

## Resources and schedule

The delivered header requests one node, 24 CPU cores, 300 GiB host memory, two A100 GPUs, and two
hours. The full run uses `bii-gpu` with reservation `bi_fox_dgx`, leaving six of the node's eight
GPUs free. Account, partition, and reservation remain site options rather than script headers.

There is one sequential target, so accelerator parallelism is one job and CPU parallelism is the
24 allocated cores. No other task-owned job will run concurrently with it.

## Expected time and reserve

The README reference token count is `15,000 * 144.84 = 2,172,600` useful tokens. At the measured
754.0 tokens/s, generation projects to 48.0 minutes. Allow 12 minutes for environment, checksums,
and model startup, 10 minutes for full evaluation/file copies, and 5 minutes variability: expected
end-to-end time is about 75 minutes. The two-hour request retains about 45 minutes job reserve,
while the overall eight-hour task budget retains several additional hours for one bounded repair,
`report.json`, and final artifact checks.

At the first completed 256-sample chunk of the full run, compare its rate to 754 tokens/s. A rate
below about 500 tokens/s projects generation past 73 minutes; record a re-plan before continuing.
No new work begins once fewer than 20 minutes remain in the job allocation.

## Full-run checkpoint

Slurm job `23669717` completed its first three 256-sample chunks in 47.309, 32.371, and 34.263
seconds. Using the latter two steady-state chunks, the remaining 14,232 samples project to about
31 minutes 37 seconds of generation. This is faster than the conservative 48-minute preflight
projection, so the original resources and schedule remain unchanged.

## Completion

The full generation/evaluation job `23669717` completed with exit code `0:0` in 50:09 and peak
host RSS 179,017,108 KiB. LoadGen recorded all 15,000 unique QSL indices (0 through 14,999) with
no warnings or errors. The evaluator initially exposed missing language runtimes: Node.js, Ruby,
TypeScript, and PHP cases all scored zero. Site Node.js 24.22.1 and Ruby 3.4.3 modules plus a
network-free Node TypeScript compatibility shim restored those evaluators. A local implementation
of the only Lodash API used by the JavaScript tests (`isEqual`) restored the JavaScript harness.
The final evaluator job `23671954` completed with exit code `0:0` in 4:46. No PHP executable or
permitted local container image exists on the platform, so all 846 PHP cases remain failed and the
measured aggregate MBXP result is 44.16.
