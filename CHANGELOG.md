# Changelog

## 0.2.4

No code change. Adds measured benchmarks for MedGemma 2 26B-A4B-it Q8_0 on Gufo 0.46.0
(`docs/benchmarks.json`, `docs/BENCHMARKS.md`).

## 0.2.3

Declares only the API floor (`>= 0.3.111`), so later Gufo revisions accept the extension. No code
change. It includes Gufo experimental or family headers, which Gufo may change; if one breaks the
build, a later release fixes it.

## 0.2.0

Adds the Q8_0 form of MedGemma 2 26B-A4B-it beside BF16. BF16 is unchanged.

- New model id `medgemma-2-26B-A4B-it-Q8_0`, reported by a loaded Q8_0 model; the BF16 id
  `medgemma-2-26B-A4B-it` is unchanged. Still one provider (`medgemma2`) and one artifact key
  (`manifest:medgemma-2-26B-A4B-it`).
- The directory probe now claims a directory whose text GGUF has file type BF16 or Q8_0. Q6_K and
  Q4_K_M are not claimed.
- The Q8_0 text file is served with the BF16 vision sidecar. The Q8_0 sidecar is not supported (it
  stores Q8_0 and F16 matrices the encoder does not load); a directory holding it fails to load
  with a message naming the BF16 sidecar.
- Catalogue: `quantization` is `["BF16", "Q8_0"]`; the description names both.
- Q8_0 uses the engine's existing quantized path as vendored; no kernel is new.
- Documentation: Q8_0 pins in `docs/WEIGHTS.md`, new gates Q-S1 and Q-IMG in `docs/models/medgemma-2-26b-a4b/EVAL.md`
  (no existing limit changed), and a 0.2.0 section in `docs/QUALITY.md`.
- Measured on gfx1151 (`docs/QUALITY.md`): Q8_0 decodes 48.5 tokens/s (median of three, idle
  host; BF16 28.1) in 30.46 GiB of GPU-visible memory at peak (BF16 52.53); a text and an image
  request through `gufo serve llm` complete. Parity against the CPU reference on the Q8_0 file
  passes on two of three prompts in decode and in prefill and fails on `e1-chads` in both (a
  router near-tie, measured; limits unchanged). Image parity on the sample chest X-ray passes
  (mean KL 2.1e-02 against the limit 4.505e-02 frozen from BF16).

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
