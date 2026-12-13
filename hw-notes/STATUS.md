# STATUS, medgemma-q8 package q8-ref (P2)

Labels: written / compiled / cpu-tested / reference-captured / measured. Nothing here is "measured" on a device.

| Item | Label | Where |
|---|---|---|
| Public v0.1.0 (`afa004a`) staged to `$W/medgemma-q8-ref` | compiled (`medgemma_reference_probe` only, 37 s) | `$W/medgemma-q8-ref.build` |
| Model directory `MD` (`medq8-mkdir.sh`, run) | written, links resolve | `$W/medgemma-q8.gpu/model-q8` |
| `medq8-r1-e1` (R1-Q8) | reference-captured (3 ids; token files byte-equal to 0.1.0's; file sha256 equals the pin; about 2 min per prompt, 15.6 GB max RSS (mapped file)) | kit `$K/out/medq8-r1-e1-20261213T062641Z`; files `$W/medgemma-q8.gpu/r1/<id>.{i32,g4lg,trace}` |
| Q-X1 `q8-vs-bf16.txt` | cpu-tested (information), numbers in `hw-notes/results/q8-vs-bf16.txt` | `$W/medgemma-q8.gpu/r1/q8-vs-bf16.txt` |
| Q-X2 tool `llama_logits` | compiled against muse-q4-llama b11719 | `$W/medgemma-q8.gpu/llama/llama_logits` |
| Q-X2 run (`medq8-llama-e1`) | cpu-tested (information), `hw-notes/results/llama-vs-r1.txt` | kit `$K/out/medq8-llama-e1-20261213T065059Z`; `$W/medgemma-q8.gpu/r1/llama-vs-r1.txt` |
| Device payloads (gpu-1-serve-parity, gpu-2-speed, gpu-3-image-parity, g5-encoder, g5-reference, url-install, url-smoke) | written, `bash -n` clean, NOT run | `hw-notes/payloads/`, copies in `$K/payloads/` |

Notes: the R1-Q8 job's directory has an `overlap` file (another lane was busy): irrelevant for a reference. Base of this work: public v0.1.0
(`afa004a`); the reference code is the same in 0.2.0 (rerun `medq8-r1-e1` only if a merged 0.1.1 changes `reference.cpp` or what R1 depends on).
Sidecar link currently points at the Library copy (no local BF16 mmproj copy existed at 07:25). Payload copies in `$K/payloads/` equal this branch.
See RECIPES.md section 7 for deviations.
