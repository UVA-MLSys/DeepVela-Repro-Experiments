# Stable Diffusion XL reproduction plan

## Workload

One target, `stable-diffusion-xl`: build an isolated Python environment and
LoadGen from the supplied source; run the repository SDXL fp16 PyTorch backend
on one A100 in Offline accuracy mode over all 5,000 COCO-2014 captions; run
`tools/accuracy_coco.py` over LoadGen's complete accuracy log.

## Measured costs

- Preflight job 23659380 completed two samples end to end in 72 seconds on one
  A100 80GB with 16 CPUs and 192GB requested memory. Peak host RSS was 6.24GB.
- Clean environment installation plus LoadGen compilation took 47 seconds in
  job 23658857.
- After warmup, SDXL generation measured about 1.94 seconds per image. The
  two-record evaluator completed successfully and printed both FID and CLIP.
- The complete accuracy log is projected at about 31GB because each 1024x1024
  RGB result is hex encoded. The workspace has 5.5TB free.

## Resources and schedule

The full run is one Slurm job using one A100, 16 CPU cores, and 192GB RAM. The
stages are serial because model execution produces the LoadGen log consumed by
the evaluator. The `bii-gpu` reservation had all eight GPUs allocated at launch,
so the run uses the permitted `gpu` fallback without a reservation. No other
targets or ready stages exist to overlap.

## Expected time and reserve

At 1.94 seconds/image, generation projects to 2h42m. Model startup, five
warmups, JSON serialization, the benchmark's internal CLIP/FID pass, and the
required external evaluator bring the working projection to 3h30m. The initial
9h request received a scheduler start estimate beyond the overall 10h budget,
so it was cancelled before starting. A 5h request then received a 10:31 start
estimate and was also cancelled before starting. The measured run was re-planned
with a 3h45m header after refining the measured breakdown to 2h42m generation,
about 20 minutes for JSON serialization, and about 20 minutes for each evaluator.
The remaining 23 minutes cover variability, artifact validation, and writing
`report.json`.

## Repair record

Full job 23660072 failed before model startup because an unpinned resolver chose
an uncached torchvision 0.29.2 wheel. Torch 2.15.0 and torchvision 0.29.1 were
pinned to the versions used by the successful first preflight. Clean job
23660493 then rebuilt from only the shared offline cache and completed the
two-sample run and evaluator in 2m26s, so the full target returns through
`--from build` with the repaired delivered script.

## Full-run rate re-plan

At 252 of 5,000 outputs, job 23660880 sustained 13 images per 30 seconds,
or 2.31 seconds/image including LoadGen serialization. Generation therefore
projects to 3h12m. The measured sequential CLIP rate projects about 41 minutes
for each of the internal and external evaluator passes, moving the end-to-end
projection to about 4h40m. The delivered header and running allocation were
extended to 5h30m, retaining roughly 50 minutes for FID, variance, and closeout.

Slurm denied extending running job 23660880, so it was cancelled at 5% rather
than allowed to time out. The task-required external `accuracy_coco.py` pass is
the metric source; `main.py` also scores and retains the identical generations
internally before that pass. The delivered launcher now suppresses only this
duplicate internal scoring and image retention. Full generation, LoadGen's
5,000-image accuracy log, the external repository evaluator, and its FID metric
are unchanged. This path is bounded-validated before relaunch.

The generic A100 request placed validation job 23661549 on a 40GB device. It
was cancelled during startup, and the delivered header now requests the
`a100_80gb` feature explicitly so every measured run matches the fixed platform.

After duplicate scoring was removed and validated, the measured full projection
became 3h12m generation plus about 41 minutes for the sole external evaluator,
or 3h53m total. A 5h30m request received a 12:37 start estimate, so pending job
23661914 was cancelled and the delivered envelope tightened to 4h30m, retaining
about 37 minutes of reserve while improving backfill eligibility.

The 4h30m request then received a 10:29 start estimate. Correct-platform
validation measured diffusion about 5% faster than the earlier generic-device
sample, refining the total projection to about 3h44m. Pending job 23662042 was
cancelled and the final header set to 4h, the shortest envelope supported by
measured generation and evaluator work.

The external evaluator measurement was corrected from 0.406 to 4.06
images/second, projecting 20.5 minutes rather than 41 minutes. Correct-platform
end-to-end time is therefore about 3h29m. Pending job 23662175 was replaced with
a measured 3h45m envelope, retaining roughly 16 minutes for variance and
closeout.
