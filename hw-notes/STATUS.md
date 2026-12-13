# STATUS, medgemma-q8 package q8-ref (P2)

Labels: written / compiled / cpu-tested / reference-captured / measured. Nothing here is "measured" on a device.

| Item | Label | Where |
|---|---|---|
| Public v0.1.0 (`afa004a`) staged to `$W/medgemma-q8-ref` | compiled (`medgemma_reference_probe` only, 37 s) | `$W/medgemma-q8-ref.build` |
| Model directory `MD` (`medq8-mkdir.sh`, run) | written, links resolve | `$W/medgemma-q8.gpu/model-q8` |
| `medq8-r1-e1` (R1-Q8) | PENDING | see below |
| Q-X1 `q8-vs-bf16.txt` | PENDING | |
| Q-X2 tool `llama_logits` | compiled against muse-q4-llama b11719 | `$W/medgemma-q8.gpu/llama/llama_logits` |
| Q-X2 run (`medq8-llama-e1`) | PENDING | |
| Device payloads (gpu-1-serve-parity, gpu-2-speed, gpu-3-image-parity, g5-encoder, g5-reference, url-install, url-smoke) | written, `bash -n` clean, NOT run | `hw-notes/payloads/`, copies in `$K/payloads/` |
