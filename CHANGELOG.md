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
- GPU gates are not yet recorded: see `docs/QUALITY.md`.
