# Weights

This extension ships no weights. `gufo model install` downloads the pinned ggml-org files below
when the user asks for them. The weights are provided by Google under
the Health AI Developer Foundations (HAI-DEF) terms, linked from the GGUF metadata:
<https://developers.google.com/health-ai-developer-foundations/terms>. Accepting them is the
user's step.

## Pins

| Source | Revision |
| --- | --- |
| `google/medgemma-2-26B-A4B-it` (gated) | `7b3cfd24a9016d61812993108993b225c840f38e` |
| `ggml-org/medgemma-2-26B-A4B-it-GGUF` (conversion of the revision above) | `81e8c820099d82ce84cdc907dcc9618f9749e976` |

## Files the extension accepts

Both files go in one directory (`--model <dir>`).

| File | Bytes | sha256 |
| --- | ---: | --- |
| `medgemma-2-26B-A4B-it-BF16.gguf` | 50,505,136,992 | `e20d7cb85f94c773193719512fd0618dd260b81ff84cbec2075497ea2efb1eb5` |
| `mmproj-medgemma-2-26B-A4B-it-BF16.gguf` | 1,194,828,000 | `f773d51c2cfb97e63503b08d4d4854eb0391c46f393ef9bff2faa35b56ffbe8b` |

The BF16 form is the first two files. The Q8_0 form (release 0.2.0) takes the Q8_0 text file below
with the same BF16 sidecar.

### Q8_0 (0.2.0)

Same repository and revision as above: `ggml-org/medgemma-2-26B-A4B-it-GGUF` at
`81e8c820099d82ce84cdc907dcc9618f9749e976`.

| File | Bytes | sha256 | Role |
| --- | ---: | --- | --- |
| `medgemma-2-26B-A4B-it-Q8_0.gguf` | 26,859,860,832 | `277c033e71556639ad7bdb1d46af070a8b4c3b68bb2c0c130801b712b251b213` | text model, served |
| `mmproj-medgemma-2-26B-A4B-it-BF16.gguf` | 1,194,828,000 | `f773d51c2cfb97e63503b08d4d4854eb0391c46f393ef9bff2faa35b56ffbe8b` | vision sidecar, served with the Q8_0 text file |
| `mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf` | 806,408,160 | not used | **not used and not supported**: it stores Q8_0 and F16 matrices, which the vision encoder does not load |

A directory that holds the Q8_0 sidecar fails to load with a message naming the BF16 sidecar.

**The Q8_0 text file is ggml-org's quantization of the BF16 file. It is not Google's bytes.** The
comparison below (1,014 of 1,014 tensors identical to Google's checkpoint) holds for the BF16
files only; no such comparison was made for the Q8_0 file, whose matrices are quantized.

## Gufo model catalogue

After accepting the terms above, choose one of the two installation IDs.
`medgemma-2-26b-a4b-it` selects BF16 and `medgemma-2-26b-a4b-it-q8_0`
selects Q8_0. Each selects one text file and the same BF16 vision projector
in its own directory. The [model lock](../models.lock.json) records the
conversion revision, sizes and SHA-256 digests. The Q8_0 projector is excluded.
To check the metadata offline, run `python3 tools/models/lock.py --check
/path/to/medgemma-gufo-extension` from the Gufo source directory.

## Getting them

Either use a conversion whose files hash as above, or convert Google's checkpoint with
llama.cpp's `convert_hf_to_gguf.py` (`--outtype bf16`, and again with `--mmproj`; commands in
the [model card](models/medgemma-2-26b-a4b/README.md#your-own-conversion)). The conversion
has not been run for this release (assumed to produce the same bytes only if it uses the same
converter version as the pinned conversion).

## Comparison with Google's files

Both pinned BF16 GGUF files were compared with Google's safetensors on the CPU (label: cpu-tested,
2026-12-10): every tensor shape, then every payload (BF16 byte for byte, F32 as the widened
BF16 values, the patch embedding after the converter's reshape and permutation). Result:
**1,014 of 1,014 tensors identical** (BF16 files only), 657 text tensors in the text file and 356 vision tensors
in the sidecar, plus `rope_freqs`, which the converter generates, with no unmapped or extra
tensor. The record is
[docs/models/medgemma-2-26b-a4b/artifacts/bf16-gguf-vs-safetensors.json](models/medgemma-2-26b-a4b/artifacts/bf16-gguf-vs-safetensors.json).

## Licence of the weights

HAI-DEF terms of use and prohibited use policy (link above). The extension does not
redistribute them and makes no clinical claim.
