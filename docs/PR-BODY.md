## Release

- Extension and version: medgemma 0.1.0 and 0.2.0 (one registry entry, two releases)
- Commit: 0.1.0 `afa004a63a145b65cac90325b9c2bd09a0fa48df`; 0.2.0 <!-- full 40-character revision, filled at tagging -->
- Changes since the previous release: 0.1.0 is a new extension. 0.2.0 adds the Q8_0 form of the same model beside BF16 (compare `v0.1.0...v0.2.0`).

A new extension that serves Google's MedGemma 2 26B-A4B-it (text and image input) on the GPU
(HIP, gfx1151) from a model directory. 0.1.0 serves BF16. **0.2.0 adds Q8_0**: the text file
`medgemma-2-26B-A4B-it-Q8_0.gguf` served with the BF16 vision sidecar, model id
`medgemma-2-26B-A4B-it-Q8_0` (the BF16 id `medgemma-2-26B-A4B-it` is unchanged). Registry entry
fields: `base_model` "MedGemma 2", `quantization` ["BF16", "Q8_0"], `drafting` [], `image_input`
true, no `variant_of`, `license` "MIT", `api_version` ">= 0.3.76", `platforms` ["linux"].
Still one provider (`medgemma2`) and one key
(`manifest:medgemma-2-26B-A4B-it`).

## What 0.2.0 changes

- The directory probe claims a text GGUF of file type BF16 or Q8_0 (Q6_K and Q4_K_M are not claimed).
- A loaded Q8_0 model reports the id `medgemma-2-26B-A4B-it-Q8_0`.
- The Q8_0 sidecar is not supported; a directory holding it fails to load with a message naming the BF16 sidecar.
- No new kernel: Q8_0 uses the engine's existing quantized path as vendored. No host change is needed.
- Documentation: Q8_0 pins, new gates Q-S1 and Q-IMG, and a 0.2.0 section in `docs/QUALITY.md`.

## Checklist

- [x] Source license (SPDX): MIT. Third-party code (the gemma4 engine donor and Gufo kernel excerpts, both MIT) is in `THIRD_PARTY_NOTICES.md` and `LICENSES/`.
- [x] Model weight licenses and how users obtain the weights: Google's Health AI Developer Foundations terms, for both forms. Not bundled and not downloaded; there is no `models[]` recipe and nothing is redistributed. The user accepts the terms on `google/medgemma-2-26B-A4B-it`, then converts Google's files with llama.cpp's `convert_hf_to_gguf.py` or uses GGUF files whose sha256 values match `docs/WEIGHTS.md`, and puts the text file and the BF16 sidecar in one directory.
- [x] The maintainers listed in the entry agree to be contacted about it
- [ ] Builds with `gufo extension install <source>@<commit>` on: linux x86-64, Gufo 0.41.0. 0.2.0: <!-- result of the install by URL from the tagged commit -->
- [x] `base_model`, `quantization`, `drafting`, `image_input` describe what these releases serve (see the fields above)
- [ ] Evidence: `docs/QUALITY.md`, with each result's output directory and copies of the small evidence files in `docs/artifacts/gpu-0.1.0/` (BF16) and `docs/artifacts/gpu-0.2.0/` (Q8_0). 0.1.0: see the disclosures below. 0.2.0: <!-- evidence placeholders: Q-G3, Q-G4, Q-IMG, Q-S1, Q-G9, each with its output directory -->
- [ ] `index.json` regenerated with `tools/registry.py index`; `tools/registry.py check` passes

## Evidence for 0.2.0 (placeholders, filled from the device run)

| Item | Result | Output directory |
| --- | --- | --- |
| Q-G3 decode vs R1-Q8, three prompts | TBD | TBD |
| Q-G4 prefill vs R1-Q8, three prompts | TBD | TBD |
| Q-IMG text then image request | TBD | TBD |
| Q-S1 decode tokens/s, median of three, idle host | TBD (limit 36.0) | TBD |
| Q-G9 memory and time to first token | TBD | TBD |

Until filled, every Q8_0 device result is `not run`.

## Disclosures

- **Vendored engine.** The engine is vendored from gemma4 0.3.0
  (`franzmoca/gemma4-gufo-extension` at `5a6a986e480a8bc79c46a46a7f641b2c66d7fc4f`, MIT), with
  credit. `VENDORED.md` lists every difference: renames so both extensions load in one process,
  the MedGemma tests and tools, the directory glue and the removal of options. The reason for a
  separate extension rather than a flavor of gemma4: a flavor would need a core extension that
  exports a target, and gemma4 exports none.
- **`manifest:` key for a directory root.** The artifact key is `manifest:medgemma-2-26B-A4B-it`
  on a directory holding one text GGUF (BF16 or Q8_0) and its vision sidecar. `gguf:gemma4` belongs
  to gemma4 and is not claimed; a bare `.gguf` is never claimed.
- **The BF16 sidecar is used with both text files.** The Q8_0 text file is served with
  `mmproj-medgemma-2-26B-A4B-it-BF16.gguf`, the path the 0.1.0 image request measured, with no
  encoder change. The Q8_0 sidecar (806,408,160 bytes) stores Q8_0 and F16 matrices the encoder does
  not load, so it is not supported; the cost is about 0.36 GiB more device memory than it would take.
- **The Q8_0 file is not Google's bytes.** It is ggml-org's quantization of the BF16 file. The
  1,014-tensor identity with Google's checkpoint holds for the BF16 files only.
- **llama.cpp is not a gate.** Its CPU matmul rounds activations to 8 bits, which the gemma4
  extension measured at mean KL 0.42 against the FP32 reference on a Gemma 4 26B-A4B; the reference
  for parity is this extension's scalar CPU reference (R1) over the same file. A llama.cpp comparison
  on the Q8_0 file is reported as information only, with no limit.
- **No options.** The image budget is fixed at 1120 soft tokens and nothing is declared as an option.
- **Drafter code unreachable.** The engine's drafter code is carried and compiled but not
  reachable: `speculative` is empty and `drafting` is `[]`. No drafter file exists for MedGemma 2
  26B-A4B in the two public GGUF repositories checked on 2026-12-13.
- **HAI-DEF weights** are not bundled and not downloaded, for either form.
- **Not a medical device.** No clinical claim is made.
- **Evidence for 0.1.0 (measured on gfx1151, `docs/QUALITY.md`).** G3, GPU decode against the CPU
  reference R1 (`--half-kv`, FP32 activations, same BF16 file): mean KL 1.7e-05, 3.6e-07 and
  3.6e-07 on three prompts, top-1 identical on every row (limit 1e-4). `gufo serve llm` on the
  model directory at a 131,072-token context: one text and one image request (CC0 chest X-ray at
  1120 soft tokens) complete with finish `stop`; 52.53 GiB peak GPU-visible memory, 1.45 GiB
  server RSS, about 28 tokens/s decode and 0.14 s / 1.60 s time to first token (text / image),
  one measurement under CPU load. The engine's four GPU kernel tests pass.
- **G4 fails on one prompt (BF16, 0.1.0); the limit is not loosened.** One-call prefill against R1: 1.9e-05
  and 7.4e-05 on two prompts (limit 1e-3), **1.06e-02 on `e1-chads`**. The excess sits on two
  adjacent rows (KL 0.060 and 0.285; mean of the other 31 rows 1.7e-04), with the top-1 token equal
  to R1's on every row; decode of the same tokens matches at 3.6e-07. Prefill above 16 rows uses
  the engine's binary16-activation GEMMs, decode the FP32-activation projections. Measured after
  the tag (`docs/QUALITY.md`, "G4 on e1-chads"): that noise tips a router near-tie in layer 2 for
  row 23 (experts 66 and 85, margin 1.9e-4), and row 24 follows; a CPU replay of every device layer
  from its own input reproduces the device output, so it is not a code defect. State for 0.2.0:
  <!-- Q-G4 on e1-chads for Q8_0, and whether rows 23 and 24 show the same pattern -->
- **A fix to the vendored engine (0.1.0).** The BF16 file keeps its tied vocabulary head in BF16 on the
  device; the batched and prefill GEMMs skip BF16, so logits of any multi-row forward were left
  unwritten (single-session decode was unaffected). Rows now take the one-row BF16 GEMV each
  (`VENDORED.md` section 9). Found and fixed on the device; all numbers above are from the fixed
  build. This path is taken only for BF16 weights, not for Q8_0.
- **Measured after the tag** (same build, `docs/QUALITY.md`): G5 at 1120 on the sample chest X-ray,
  reported as the first BF16 run and frozen as the limit: mean KL 4.504e-02 over 48 rows, top-1
  47/48 (the 16 prompt rows of the one-call prefill 1.35e-01, the 32 decoded rows 1.2e-04); the
  `gufo prompt` route completes.
- **Not run.** For both releases: two of the five E1 prompts and the 1542-token conversation, the
  other ten E3 smoke requests, transformers reference R2, E4 task agreement, MTP, multi-image,
  volumes, clinical accuracy. For 0.2.0 additionally: Q4_K_M and Q6_K, the Q8_0 sidecar, and every
  Q8_0 device result not filled in above. For 0.1.0: repeated speed medians on an idle host.
- **Host change.** None needed.

This PR requests the registry's normal exact-source review; no reviewed-listing status is claimed.
