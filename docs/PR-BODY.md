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
- [ ] Evidence: `docs/QUALITY.md`. G3, G4, G5, serve smoke and G9 read `not run` until the hardware run fills them; CPU checks are listed there.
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
- **Evidence.** Every GPU evidence cell in `docs/QUALITY.md` reads `not run` in this draft.
  Not run at all: transformers reference R2, E4 task agreement, Q8_0, MTP, multi-image,
  volumes, the 1542-token conversation.
- **Host change.** None needed.

This PR requests the registry's normal exact-source review; no reviewed-listing status is claimed.
