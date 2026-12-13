# Hardware payloads

Shell payloads for the on-device checks of `docs/models/medgemma-2-26b-a4b/EVAL.md`. Each takes one
argument, an output directory (`KITOUT`), and writes `env.txt`, logs and `time -v` files there.

Set before running: `W` (work root with the staged source, its build tree, the Gufo SDK and a Python venv with
numpy) and `LIB` (the model directory: BF16 GGUF plus its mmproj sidecar). The staged source is `$W/medgemma-gufo-extension`,
the build tree `$W/medgemma-gufo-extension.build`, run files `$W/medgemma-gufo-extension.gpu/{r1,gpu,img,serve}`.

- `med2-r1-e1.sh`: reference R1 (scalar CPU, `--half-kv`) for `IDS` (default: five chat prompts; `e1-long` only when named).
- `med2-gpu-1-load.sh`: module install into a fresh store, load, one greedy prompt.
- `med2-gpu-2-parity.sh`: G3 (decode) and G4 (one-call prefill) against R1 for `IDS`.
- `med2-gpu-3-serve.sh`: `gufo serve llm` on the directory, one text and one image request, speed and memory.
- `med2-gpu-4-image-parity.sh`: optional G5 image parity at 1120 soft tokens.
