# Hardware payloads

Shell payloads for the on-device checks of `docs/models/medgemma-2-26b-a4b/EVAL.md`. Each takes one
argument, an output directory (`KITOUT`), and writes `env.txt`, logs and `time -v` files there.

Set before running: `W` (work root with the staged source, its build tree, the Gufo SDK and a Python venv with
numpy) and `LIB` (the model directory: BF16 GGUF plus its mmproj sidecar). The staged source is `$W/medgemma-gufo-extension`,
the build tree `$W/medgemma-gufo-extension.build`, run files `$W/medgemma-gufo-extension.gpu/{r1,gpu,img,serve}`.

- `med2-r1-e1.sh`: reference R1 (scalar CPU, `--half-kv`) for `IDS` (default: five chat prompts; `e1-long` only when named).
- `med2-gpu-1-load.sh`: module install into a fresh store, load, one greedy prompt.
- `med2-gpu-2-parity.sh`: G3 (decode) and G4 (one-call prefill) against R1 for `IDS`, all on one model load
  (`medgemma_gpu_probe --batch`).
- `med2-gpu-3-serve.sh`: `gufo serve llm` on the directory, one text and one image request, speed and memory.
- `med2-gpu-5-serve-parity.sh`: the serve check and then G3/G4 parity in one device job (two model loads).
- `med2-gpu-6-g5-prefill-diag.sh`: the G5 device part, a prefill diagnostic (e1-chads one-call prefill with residual
  taps; prefill in chunks of 16 and 8 rows) and the `gufo prompt` route, in one device job.
- `med2-g5-encoder.sh` (CPU only): the sample image resized at 1120 soft tokens and the scalar reference encoder's rows.
- `med2-gpu-4-image-parity.sh`: optional G5, device part: HIP encoder against the reference rows, then the GPU image
  prompt (greedy generation and teacher-forced logits).
- `med2-g5-reference.sh` (CPU only): the scalar text reference on those tokens with the reference encoder rows, and the
  G5 comparison.
