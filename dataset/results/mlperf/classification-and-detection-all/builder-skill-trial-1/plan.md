# Full reproduction plan

Written 2026-11-30 after bounded `reproduce.sh` preflights and before full launch.

## Workload and dependencies

Each of the six `tasks.json` targets independently performs: target-local clean source copy and
instrumentation; offline cached Python environment construction; local LoadGen build; full dataset
preprocessing; Offline AccuracyOnly inference; repository evaluator; artifact validation. No target
reads another target's state. The two Retinanet targets use the same fixed OpenImages manifest but
produce backend-specific preprocessing/output in separate target trees. Success is recorded by
`build.ok` and `run.ok` only after the evaluator exits zero.

## Measured costs

| Target pattern | Bounded evidence | Measured elapsed / memory | Planning implication |
|---|---|---|---|
| ONNX ResNet50 GPU | job 23661428, 4 images, run-only after environment repair | 11 s, 721 MB; CUDA provider active | full ImageNet run expected well below 1 h |
| ONNX Retinanet GPU | job 23661699, 2 images, full clean invocation | 43 s, 1.20 GB; CUDA provider active | sequential image preprocessing dominates; reserve 5 h |
| PyTorch Retinanet GPU | job 23661685, 2 images, run-only after clean build | 22 s run-only; preprocessing 1.3 s; CUDA device active | 24,781 / 2 * 1.3 s = 4.47 h preprocessing upper projection; reserve 5.5 h including inference/evaluation |
| TVM INT8 CPU | job 23661695, 4 images, full clean invocation | 1 m 53 s, 2.05 GB; inference portion 4.17 s | padded batch and startup dominate tiny sample; project <1 h for 1,563 full batches across four arenas |
| TensorFlow ResNet50 GPU | job 23661909, 4 images, full clean invocation | 2 m 35 s; TensorFlow GPU device active | full ImageNet run expected well below 1 h |
| Common environment | successful preflights | cached installs 1-7 s; local LoadGen build 28-36 s | <1 min per target |

The first full launch, ONNX ResNet50 job 23661916, completed all 50,000 samples in 2 m 50 s
with 2.86 GB maximum resident memory and measured accuracy `76.450%`. PyTorch ResNet50 exposed
three adapter-contract defects in successive bounded runs (checkpoint form, CUDA-to-NumPy transfer,
and backend result container shape); rerun 23662350 tests the final narrow repair before full launch.

Reference documentation lists full ImageNet as 50,000 images. The executable OpenImages manifest
contains 24,781 images (despite the documentation's 24,576 count), and the full run uses all 24,781.

## Resources and schedule

- GPU targets: Slurm partition `gpu` fallback because the `bii-gpu` reservation had all eight A100s
  allocated during preflight; account `bii_dsc_community`; one A100, 16 CPUs, 128 GB, six hours per
  original script header. The scheduler's generic `gpu` alias spans 40 GB and 80 GB A100s, so full
  scored GPU work is constrained to the `a100_80gb` feature. RetinaNet uses 256 GB host memory
  because its 24,781 cached 800x800 float tensors occupy about 190 GB before Offline inference.
- CPU target: partition `standard`, 16 CPUs, 128 GB, CUDA disabled. The generic header's GPU request
  is overridden with `--gres=none` because Slurm directives cannot vary with `--target`; runtime
  remains CPU-only. TVM receives four arenas of four threads.
- Submit the six target invocations in exact `tasks.json` order. Independent scheduler jobs may
  overlap. At most the five independent GPU targets can run concurrently across the fallback GPU
  partition; the reserved eight-GPU node is not used, so its free-GPU requirement is not consumed.
- CPU environment/build/preprocessing overlaps accelerator work. Each target writes only within its
  own directory, so there are no environment or output races.

## Expected time and reserve

The longest measured projection is PyTorch Retinanet at about 4.5 h preprocessing plus startup,
inference and evaluation, planned as 5.5 h. Other targets should finish inside that window. Expected
overall wall time after scheduling is therefore 5.5 h, with 2.5 h of the eight-hour task limit held
for queue delay, one repair cycle, `report.json`, artifact checks, and clean-script verification.

Re-plan at 02:13: serial OpenImages preprocessing was the dominant 4.47 h projection. The delivered
script now performs only the independent decode/resize/cache writes with 16 workers and retains the
original ordered metadata loop. Measured PyTorch inference projects to about 1.2 h and ONNX inference
to under 30 min; replacement full jobs 23662531 and 23662532 therefore reserve three hours each.

Measured full outcomes superseded those conservative projections: ONNX RetinaNet job 23662531
completed in 22 m 9 s at `mAP=37.580%`. PyTorch RetinaNet's first full job exposed a 32-image output
container mismatch hidden by the two-image preflight; its logs were preserved, the adapter was
repaired, and clean job 23663401 completed in 31 m 18 s at `mAP=37.552%`. CPU INT8's initial
four-arena rate projected past its immutable two-hour deadline, so it was stopped early and run-stage
job 23662789 reused the complete cache with eight four-thread arenas on 32 CPUs, completing in
1 h 2 m 44 s at `accuracy=75.788%`.

## Re-plan triggers

- After the first few percent of either Retinanet detail log appears, compare observed preprocessing
  or query completion rate to the 5.5 h projection.
- Group failures by their first concrete traceback/error line; apply one repair to every affected
  target, and rerun only with `reproduce.sh --from <stage>`.
- If projected completion exceeds six hours for a target or the overall eight-hour limit less the
  final 30-minute reporting reserve, stop launching replacement work and report all measured full
  results available.
