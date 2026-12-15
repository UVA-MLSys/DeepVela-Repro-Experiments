# Reproduction plan

## Workload and dependencies

Run the six targets in `tasks.json` order.  Each target validates inputs, creates a target-local
Python 3.11 environment from the shared offline UV cache, runs the documented Offline LoadGen
accuracy pass, and invokes the repository evaluator.  Both RetinaNet targets share only the
identical 800x800 NCHW preprocessing product in `.retinanet-preprocessed`.

## Measured costs

- Environment installation: 6-48 seconds (25-66 packages) from the shared cache.
- ResNet50 ONNX GPU: four images in 0.431 seconds; CUDA provider verified.
- ResNet50 PyTorch GPU: four images in 0.078 seconds; `cuda:0` verified.
- ResNet50 INT8 CPU departure: four images in 0.099 seconds; clean rebuild and evaluation passed.
- ResNet50 TensorFlow GPU: four images in 0.379 seconds after about two minutes of graph/startup;
  the A100 and cuDNN 8.9 were verified.
- RetinaNet ONNX GPU: four images preprocessed in 1.1 seconds and inferred in 1.092 seconds
  (3.66 images/s); CUDA provider verified.
- RetinaNet PyTorch GPU: a four-image preflight reached `cuda:0` and passed; the later 32-image
  batch validation also passed and supplied the throughput measurement below.

## Re-plan 1

Trigger: the full-size RetinaNet PyTorch batch check completed.  A 32-image batch took 2.961
seconds (10.8 images/s) without a memory failure, compared with 1.718 seconds for the underfilled
four-image check.  Full PyTorch inference is therefore projected at about 38 minutes rather than
the original 2.5-hour allowance.  The schedule and one-at-a-time full-run ordering are unchanged;
the revised total is under six hours, retaining at least one hour of reserve.

## Re-plan 2

Trigger: 3.7% of full RetinaNet ONNX preprocessing completed.  The observed 15-16 images/s
projects the 24,781-image preprocessing pass at about 27 minutes.  Adding the measured 3.66
images/s inference rate gives about 2 hours 20 minutes before evaluation, inside job 23662281's
three-hour limit.  No ordering or parallelism change is needed.

## Re-plan 3

Trigger: full RetinaNet ONNX inference produced CUDA error 700 (illegal memory access) with 16
concurrent runner threads sharing one ORT CUDA session.  The run and its dependent were canceled
because the benchmark catches these exceptions and would otherwise emit empty responses.  Set
only RetinaNet ONNX runner concurrency to one and require a 32-image bounded validation before
retrying the full run; the completed shared preprocessing remains valid.

## Re-plan 4

Trigger: the repaired 32-image RetinaNet ONNX validation passed with one runner thread, no CUDA
errors, and 14.90 images/s.  Full inference now projects to about 28 minutes, and preprocessing is
already complete.  Retry from the run stage with a one-hour limit, then release the dependent
PyTorch target only on success.

## Resources and schedule

Full GPU runs use one 80 GB A100 (`a100_80gb`), 16 CPUs, and 256 GiB in Slurm.  The memory request covers the roughly
190 GB full RetinaNet preprocessed array set plus runtime state.  The INT8 full run uses the
standard CPU partition with CUDA cleared.  Full targets run one at a time in task order, so at
least seven A100s remain available to other sessions.  CPU preparation may overlap scheduler
waiting, but no full benchmark overlaps another full benchmark.

## Expected time and reserve

The conservative RetinaNet projection is 113 minutes of ONNX inference plus 30-115 minutes of
first-time preprocessing; PyTorch is budgeted another 2.5 hours.  All four ResNet50 targets are
budgeted 20 minutes each including preprocessing and startup.  Total projected execution is
5.5-7 hours, with the last hour of the eight-hour limit reserved for evaluator completion,
`report.json`, artifact checks, and a final script check.  After the first few percent of each
RetinaNet full run, update this projection from the observed preprocessing/inference rate.
