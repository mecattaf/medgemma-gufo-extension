# Vendored engine

This extension's engine is the source of the Gemma 4 extension:

| | |
| --- | --- |
| Upstream | https://github.com/franzmoca/gemma4-gufo-extension |
| Revision | `5a6a986e480a8bc79c46a46a7f641b2c66d7fc4f` (release 0.3.0, the version the Gufo extension registry reviewed) |
| Licence | MIT, Copyright (c) 2026 Francesco Moca: `LICENSES/gemma4.txt` (the upstream `LICENSE`, verbatim). The excerpts of Gufo kernels that upstream carries keep their notice in `LICENSES/gufo.txt` (verbatim) and each such file names its source |

The file layout is upstream's (flat; `hip/`, `vision/`, `tests/`, `tools/`).
Every engine source, kernel and test of the upstream revision is kept,
including the `gemma4-assistant` MTP drafter, the draft policy and the
prefill-weight layouts: this provider does not reach them (see "Directory
glue" below), and pruning them would make this copy harder to compare with
upstream. The complete list of differences from `5a6a986` follows. `git log`
of this repository starts with the import, so each item is also a commit.

## 1. Renames, so both extensions load in one process

Mechanical, applied to every source, CMake file, test and tool (not to the
JSON fixtures under `tests/fixtures/`):

| Upstream | Here |
| --- | --- |
| namespace `gufo::models::gemma4` (and the one relative `gemma4::` qualifier in `runner.cpp`) | `gufo::models::medgemma` |
| mangled `_ZN4gufo6models6gemma4...` names in `tools/ci/kernel-resources.json` | `_ZN4gufo6models8medgemma...` |
| CMake targets `gufo_gemma4`, `gufo_gemma4_hip`, `gufo_gemma4_text`, `gufo_gemma4_reference` | `gufo_medgemma`, `gufo_medgemma_hip`, `gufo_medgemma_text`, `gufo_medgemma_reference` |
| test and probe targets `gemma4_*` (`gemma4_tests`, `gemma4_*_test`, `gemma4_reference_probe`, `gemma4_vision_probe`, `gemma4_vision_generate_probe`, `gemma4_gpu_probe`, `gemma4_draft_replay`) and CMake helpers `_gemma4_*` | `medgemma_*`, `_medgemma_*` |
| ctest names `gemma4.<name>`, label and resource lock `gemma4` | `medgemma.<name>`, `medgemma` |
| entries `gemma4_register`, `gemma4_provider_register` | `medgemma_register`, `medgemma_provider_register` |
| generated header `gufo/ext/generated/gemma4_constants.hpp`, `extension_gemma4::kProvider_gemma4` | `medgemma_constants.hpp`, `extension_medgemma::kProvider_medgemma2` |
| tool dialect id `kToolDialectId = "gemma4"` (`text_contract.hpp`) | `"medgemma2"` (the host keys dialects by id; a second `"gemma4"` would replace Gemma 4's) |
| test environment `GUFO_GEMMA4_MODEL`, `GUFO_GEMMA4_MTP_MODEL`, `GUFO_GEMMA4_MMPROJ`, `GUFO_GEMMA4_FIXTURES`, `GUFO_GEMMA4_VISION_GPU` | `GUFO_MEDGEMMA_*` |
| include guards `GUFO_MODELS_GEMMA4_*`, `GUFO_TESTS_MODELS_GEMMA4_*`, `GEMMA4_*_HPP_`; test helper namespace `gemma4_test` | `..._MEDGEMMA_...`, `medgemma_test` |
| install directory `share/licenses/gufo/extensions/gemma4` | `.../medgemma` |

Unchanged on purpose: the GGUF architecture strings in `config.cpp`
(`kTargetArchitecture = "gemma4"`, `kDraftArchitecture = "gemma4-assistant"`),
every `gemma4.*` GGUF metadata key, `tokenizer.ggml.model == "gemma4"`, the
session-snapshot identities in `runner.cpp` (`gemma4-rocm-session-v1`,
`model_kind=gemma4`), the fixture schema ids, the C++ function names inside
the renamed namespace (`CreateGemma4TextRunner`, `ProbeGemma4`, ...), and
messages that name Gemma 4.

## 2. Chat template qualification

`chat_template.hpp` / `chat_template.cpp`: Google's canonical Gemma 4
template (SHA-256
`ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`), which
ggml-org's MedGemma 2 conversion embeds, is accepted beside Unsloth's
`845f1ee4` (`ChatTemplate::GoogleTemplateSha256`). It differs from Unsloth's
only by a leading Jinja comment and by raising on tool-call arguments given
as a string, which the renderer never passes; `tools/template_compare.py`
renders all 23 golden cases with it byte for byte as the goldens (reports in
`docs/models/medgemma-2-26b-a4b/artifacts/template-compare-*.json`). Written
for this port (local commit `9481620`, not upstream).

## 3. MedGemma 2 tests, fixtures, tools and model page (new files)

- `tests/medgemma_header_test.cpp` (`medgemma.medgemma_header`): binds
  MedGemma 2 26B-A4B's recorded GGUF headers (BF16, Q8_0, Q6_K, Q4_K_M and
  both sidecars, under `tests/fixtures/medgemma-2-26b-a4b/`, with Gemma 4
  26B-A4B's as the control) without the weights.
- `tests/medgemma_prompts_test.cpp` (`medgemma.medgemma_prompts`): the 21
  frozen evaluation prompts render as Google's template renders them
  (`eval_prompt_cases.json`, `eval_prompt_renders.json`).
- `tests/vision_prompt_test.cpp`: eight more sizing cases at MedGemma 2's
  image budgets (1120 for 2D images, 70 and 140 per volume slice).
- `tests/model_dir_test.cpp` (`medgemma.model_dir`): the directory probe and
  runner-option resolution below. `tests/gguf_builder.hpp` gains a `bytes()`
  accessor so the test can write its header-only GGUFs to disk.
- `tools/gguf_header_table.py`, `tools/template_compare.py`,
  `tools/gguf_safetensors_compare.py`, `tools/medgemma_official_check.py`,
  `tools/medgemma_prompt_cases.py`: header tables, template comparison, the
  GGUF-against-safetensors tensor comparison and the checks against Google's
  files.
- `tools/hw/`: inputs and helpers for the on-device checks (see its README).
- `docs/models/medgemma-2-26b-a4b/`: model page, evaluation plan, prompts and
  the comparison reports.

## 4. Directory glue and provider

- New `model_dir.hpp` / `model_dir.cpp` (host target `gufo_medgemma`):
  `ProbeMedGemmaDir` claims a directory holding exactly one `*.gguf` that does
  not start with `mmproj-`, where that file has `general.architecture`
  `gemma4`, a `general.name` that normalises (lower case, letters and digits
  only) to contain `medgemma226ba4b`, and `general.file_type` 32 (BF16). It
  never claims a GGUF path and never throws. `ResolveRunnerOptions` turns a
  directory into the text GGUF (opened, as `reader` and `model_path`) and its
  single `mmproj-*.gguf` sidecar (as `vision_model_path`, unless the caller
  named one; several sidecars and none named is an error).
- `provider.cpp`: registers provider `medgemma2` with `probe =
  ProbeMedGemmaDir`, no `probe_gguf`, no bench, prompt or chat driver (a
  directory always goes through the runner), no sampling-defaults probe (the
  runner's descriptor carries them), no speculative defaults, and `create`
  = `ResolveRunnerOptions` followed by upstream's `CreateGemma4TextRunner`
  unchanged. `extension.cpp`: the same probe-only registration for builds
  without HIP, and the tool dialect. `drivers.cpp` and `probe.cpp` are still
  compiled and no longer registered.
- `extension.cmake`: `model_dir.cpp` in `gufo_medgemma`, the
  `medgemma.model_dir` test, the header comment, and `LICENSES/` installed
  beside `LICENSE`.

## 5. Options and defaults

- `extension.json` declares no options (upstream: `--mtp-model`,
  `--draft-calibration`, `--draft-trace`, `--prefill-weights`,
  `--image-tokens`) and no speculative backend, so the host passes none and
  the engine's defaults hold: prefill weights off, no drafter.
- `provider_options.hpp`: the image budget without `--image-tokens` is 1120
  soft tokens (`kMedGemmaSoftTokens`, the `max_soft_tokens` of the image
  processor in Google's `processor_config.json` for MedGemma 2) instead of
  upstream's 280. The parsing code is unchanged.

## 6. Manifest

`extension.json`: name `medgemma`, version `0.1.0`, `api_version` `>= 0.3.76`
(built and tested against Gufo 0.41.0 only), platforms `linux` (upstream:
`linux`, `windows`), one provider `medgemma2` with key
`manifest:medgemma-2-26B-A4B-it` (a model directory; upstream's `gguf:gemma4`
is not claimed) and model id `medgemma-2-26B-A4B-it`, the renamed targets plus
`medgemma_model_dir_test`, and `licenses`.

## 7. Removed files

Upstream's `.github/workflows/release.yml`, `flake.nix`, `flake.lock`,
`README.md`, `CHANGELOG.md` and the model pages `docs/models/gemma-4-31b/`,
`docs/models/gemma-4-31b-qat/` and `docs/models/gemma-4-26b-a4b/` are not part
of this extension. Upstream's `LICENSE` is kept as `LICENSES/gemma4.txt`; the
root `LICENSE` is this extension's own.

## 8. Wording

Two comments or messages naming a hardware product (`drivers.cpp` benchmark
text, `tests/vision_encoder_test.cpp` comment) are reworded to say "the GPU" and
"an APU". No behaviour changes.

## 9. Fixes and tools added after the first run on the device

- `hip/executor.cpp`, `Executor::Project`: a BF16 weight asked for more than
  one row now takes the one-row BF16 GEMV per row. Upstream's quantized files
  never reach this case; the BF16 file keeps its tied vocabulary head in BF16
  on the device, and the batched and prefill GEMMs return without writing
  their output for BF16 (`LaunchBatchedQuantGEMMFp32` skips it), so logits of
  a multi-row forward were left unwritten. Each row now has the arithmetic of
  a single decode token. Found on the device (one-call prefill logits were
  zero past the first row; see `docs/QUALITY.md`).
- `tests/gpu_probe.cpp`: `--batch SPEC` runs several token files, each on a
  fresh session, after one model load (one line per run: token file, chunk,
  logits output, optional residual taps).

## 10. Release 0.2.0: the Q8_0 text file

Audit of the quantized path (v0.1.0 against `5a6a986`, after the renames of
section 1): `weights.cpp`, `engine.cpp`, `hip/device_model.cpp` and
`reference.cpp` (and their headers) are identical to upstream, so no
quantized branch was removed; every `hip/` and `hip/ggml/` kernel unit is
identical too. `hip/executor.cpp` differs only by section 9's block in
`Executor::Project`, taken only when `w.type == kBF16 && rows > 1`: Q8_0
keeps upstream's WMMA, batched and prefill GEMMs. At upload only BF16
tensors are rewritten as binary16 (`Uploader::Half` returns for any other
type; F16 is already binary16), so Q8_0 blocks are copied as stored.
Nothing needed fixing.

Changes against v0.1.0:

- `model_dir.hpp` / `model_dir.cpp`: `IsMedGemmaText` accepts
  `general.file_type` 32 (`LLAMA_FTYPE_MOSTLY_BF16`) or 7
  (`LLAMA_FTYPE_MOSTLY_Q8_0`); every other rule of section 4 is unchanged
  and other quantizations (Q4_K_M 15, Q6_K 18, ...) stay unclaimed. The
  resolution error reads "is not a MedGemma 2 26B-A4B BF16 or Q8_0 GGUF
  (general.file_type N)". New `ServedModelId`: `general.name` for the BF16
  file (as in 0.1.0) and for unclaimed types, `general.name` + `-Q8_0` for
  the Q8_0 file. When the caller names no sidecar, `ResolveRunnerOptions`
  now passes the directory's single `mmproj-*.gguf` through upstream's
  vision loader (`vision::Weights::Resolve`, at the text file's
  `gemma4.embedding_length`) before the text model loads; a rejected or
  unreadable sidecar fails with the loader's message followed by the remedy
  (this release runs the BF16 vision sidecar,
  `mmproj-medgemma-2-26B-A4B-it-BF16.gguf`, with both text files).
  ggml-org's Q8_0 sidecar quantizes the projections and is rejected there.
- `engine.cpp`: `Model::ModelName()` returns `ServedModelId` (still
  `gemma4` for a file without `general.name`). It feeds only the runner
  descriptor's `model_id` and the unregistered drivers' printouts; the
  session-snapshot identity is keyed on the artifact fingerprint, so the two
  files never share snapshots in any case.
- `extension.json`: version `0.2.0`; `model_ids`
  `["medgemma-2-26B-A4B-it", "medgemma-2-26B-A4B-it-Q8_0"]`. Key, options,
  targets, licences and `api_version` unchanged.
- `tests/model_dir_test.cpp`: a Q8_0 directory is claimed and resolves;
  file types 15 and 18 and a header without a file type are rejected; the id
  rule; the sidecar check and its message; with `GUFO_MEDGEMMA_MODEL`, the
  real directory reports its id, and each sidecar beside the file the GGUF
  resolves to is paired with it (BF16 accepted, Q8_0 rejected with the
  remedy). `extension.cmake`: comments only.
