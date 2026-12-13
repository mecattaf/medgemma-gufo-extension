# G4 cause, G5 and the CLI route (after the 0.1.0 tag, same build)

Scrubbed copies of the small output files of the runs described in
[../../QUALITY.md](../../QUALITY.md). Local paths are replaced by `<model-dir>`, `<run>`, `<build>`,
`<kit>`, `<src>`, `<diag>` and the like; the logit and tap files themselves are not stored.

| Prefix | Run | What it holds |
| --- | --- | --- |
| `device-job.*` | device job `med2-gpu-6-g5-prefill-diag-20261213T055745Z` (rc 0) | job log, status (peak GPU-visible memory), the three parts' exit codes |
| `g5.*` | its part `g5` | HIP vision encoder vs the scalar reference encoder at 1120 soft tokens; the GPU image prompt (greedy text, teacher-forced logits) |
| `diag.*` | its part `diag` | `medgemma_gpu_probe --batch`: `e1-chads` one-call prefill with residual taps on every layer, the same call repeated, prefill in 16-row (with taps) and 8-row forwards, `e1-mi-types` in 16-row forwards |
| `prompt.*` | its part `prompt` | `gufo prompt --model <model-dir> -c 131072`, one greedy prompt, through a module installed from this source |
| `g4diag-a.*` | CPU job `med2-g4diag-a-20261213T055747Z` | `g4diag` full forwards of `e1-chads`: FP32 (equal to R1) and with binary16 projection inputs |
| `g4diag-b.*` | CPU job `med2-g4diag-b-20261213T061859Z` | `g4diag --replay`: every layer on the device's tapped input, for the one-call prefill (FP32 and binary16 inputs) and for decode; the fourth run (16-row taps) was stopped because those taps equal the decode taps bit for bit |
| `g4-analysis.*` | analysis of the above (`tools/g4analyze.py`) | per-row KL, per-layer residual distances, replay distances, router margins and expert-set differences, projection-input magnitudes |

`tools/g4diag.cpp` is a diagnostic twin of the engine's scalar reference (`reference.cpp`), compiled
by hand against the extension's static libraries; it is not built by `extension.cmake` and is not
part of the extension. `tools/g4diag-runs.sh` is the runner the CPU jobs called.
