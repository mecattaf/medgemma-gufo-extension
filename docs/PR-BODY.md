## Release

- Extension and version: medgemma 0.1.0
- Commit: <!-- full 40-character revision, filled at tagging -->
- Changes since the previous release: new extension

A new extension that serves Google's MedGemma 2 26B-A4B-it (text and image input) on the GPU
(HIP, gfx1151) at BF16 from a model directory. Registry entry fields: `base_model` "MedGemma 2",
`quantization` ["BF16"], `drafting` [], `image_input` true, no `variant_of`, `license` "MIT",
`api_version` ">= 0.3.76", `platforms` ["linux"], `maintainers` ["@mecattaf"].

## Checklist

- [x] Source license (SPDX): MIT. Third-party code (the gemma4 engine donor and Gufo kernel excerpts, both MIT) is in `THIRD_PARTY_NOTICES.md` and `LICENSES/`.
- [x] Model weight licenses and how users obtain the weights: Google's Health AI Developer Foundations terms. Not bundled and not downloaded; there is no `models[]` recipe. The user accepts the terms on `google/medgemma-2-26B-A4B-it`, then converts Google's files with llama.cpp's `convert_hf_to_gguf.py` or uses a GGUF whose sha256 values match `docs/WEIGHTS.md`, and puts both files in one directory.
- [x] The maintainers listed in the entry agree to be contacted about it
- [ ] Builds with `gufo extension install <source>@<commit>` on: linux x86-64, Gufo 0.41.0. Not yet recorded: see `docs/QUALITY.md`.
- [x] `base_model`, `quantization`, `drafting`, `image_input` describe what this release serves (see the fields above)
- [x] Evidence: `docs/QUALITY.md`, measured on gfx1151 with Gufo 0.41.0, each result with its output directory and copies of the small evidence files in `docs/artifacts/gpu-0.1.0/`. G3 decode parity passes on three prompts; G4 prefill parity passes on two and **fails on one** (disclosed below); a text and an image request through `gufo serve llm` on the model directory complete; memory and speed are recorded.
- [ ] `index.json` regenerated with `tools/registry.py index`; `tools/registry.py check` passes

## Disclosures

- **Vendored engine.** The engine is vendored from gemma4 0.3.0
  (`franzmoca/gemma4-gufo-extension` at `5a6a986e480a8bc79c46a46a7f641b2c66d7fc4f`, MIT), with
  credit. `VENDORED.md` lists every difference: renames so both extensions load in one process,
  the MedGemma tests and tools, the directory glue and the removal of options. The reason for a
  separate extension rather than a flavor of gemma4: a flavor would need a core extension that
  exports a target, and gemma4 exports none.
- **`manifest:` key for a directory root.** The artifact key is `manifest:medgemma-2-26B-A4B-it`
  on a directory holding the BF16 GGUF and its BF16 vision sidecar. `gguf:gemma4` belongs to
  gemma4 and is not claimed; a bare `.gguf` is never claimed.
- **No options.** The image budget is fixed at 1120 soft tokens and nothing is declared as an option.
- **Drafter code unreachable.** The engine's drafter code is carried and compiled but not
  reachable: `speculative` is empty and `drafting` is `[]`.
- **HAI-DEF weights** are not bundled and not downloaded.
- **Not a medical device.** No clinical claim is made.
- **Evidence (measured on gfx1151, `docs/QUALITY.md`).** G3, GPU decode against the CPU
  reference R1 (`--half-kv`, FP32 activations, same BF16 file): mean KL 1.7e-05, 3.6e-07 and
  3.6e-07 on three prompts, top-1 identical on every row (limit 1e-4). `gufo serve llm` on the
  model directory at a 131,072-token context: one text and one image request (CC0 chest X-ray at
  1120 soft tokens) complete with finish `stop`; 52.53 GiB peak GPU-visible memory, 1.45 GiB
  server RSS, about 28 tokens/s decode and 0.14 s / 1.60 s time to first token (text / image),
  one measurement under CPU load. The engine's four GPU kernel tests pass.
- **G4 fails on one prompt; the limit is not loosened.** One-call prefill against R1: 1.9e-05
  and 7.4e-05 on two prompts (limit 1e-3), **1.06e-02 on `e1-chads`**. The excess sits on two
  adjacent rows (KL 0.060 and 0.285; mean of the other 31 rows 1.7e-04), with the top-1 token equal
  to R1's on every row; decode of the same tokens matches at 3.6e-07. Prefill above 16 rows uses
  the engine's binary16-activation GEMMs, decode the FP32-activation projections. Measured after
  the tag (`docs/QUALITY.md`, "G4 on e1-chads"): that noise tips a router near-tie in layer 2 for
  row 23 (experts 66 and 85, margin 1.9e-4), and row 24 follows; a CPU replay of every device layer
  from its own input reproduces the device output, so it is not a code defect.
- **A fix to the vendored engine.** The BF16 file keeps its tied vocabulary head in BF16 on the
  device; the batched and prefill GEMMs skip BF16, so logits of any multi-row forward were left
  unwritten (single-session decode was unaffected). Rows now take the one-row BF16 GEMV each
  (`VENDORED.md` section 9). Found and fixed on the device; all numbers above are from the fixed
  build.
- **Measured after the tag** (same build, `docs/QUALITY.md`): G5 at 1120 on the sample chest X-ray,
  reported as the first BF16 run and frozen as the limit: mean KL 4.504e-02 over 48 rows, top-1
  47/48 (the 16 prompt rows of the one-call prefill 1.35e-01, the 32 decoded rows 1.2e-04); the
  `gufo prompt` route completes.
- **Not run.** Two of the five E1 prompts and the
  1542-token conversation, the other ten E3 smoke requests, transformers reference R2, E4 task
  agreement, Q8_0, MTP, multi-image, volumes, repeated speed medians on an idle host.
- **Host change.** None needed.

This PR requests the registry's normal exact-source review; no reviewed-listing status is claimed.
