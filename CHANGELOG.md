# Changelog

## 0.1.0

First release.

- Serves MedGemma 2 26B-A4B-it (text and image input) on the GPU (HIP, gfx1151)
  from one BF16 GGUF and its BF16 vision sidecar in a model directory.
- Provider `medgemma2`, capability `text_generation`, artifact key
  `manifest:medgemma-2-26B-A4B-it` on a directory root. A bare `.gguf` is never
  claimed, so it does not compete with the gemma4 extension.
- Engine vendored from gemma4-gufo-extension 0.3.0 at
  `5a6a986e480a8bc79c46a46a7f641b2c66d7fc4f` with renames so both can load in one
  process; the differences are listed in `VENDORED.md`.
- No options. Image budget fixed at 1120 soft tokens. No drafting: the engine's
  drafter code is carried and unreachable.
- No weights are shipped and nothing is downloaded.
- The BF16 vocabulary head is computed for every row of a multi-row forward
  (one BF16 GEMV per row); the vendored engine left such rows unwritten.
- Measured on gfx1151 (`docs/QUALITY.md`): G3 decode parity passes on three
  prompts; G4 prefill parity passes on two of three and fails on `e1-chads`
  (mean KL 1.06e-02, top-1 identical); text and image requests through
  `gufo serve llm`; about 52.5 GiB peak GPU-visible memory at a 131,072-token
  context.
