# Weights

This extension ships no weights and downloads none. The weights are provided by Google under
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

## Getting them

Either use a conversion whose files hash as above, or convert Google's checkpoint with
llama.cpp's `convert_hf_to_gguf.py` (`--outtype bf16`, and again with `--mmproj`; commands in
the [model card](models/medgemma-2-26b-a4b/README.md#your-own-conversion)). The conversion
has not been run for this release (assumed to produce the same bytes only if it uses the same
converter version as the pinned conversion).

## Comparison with Google's files

Both pinned GGUF files were compared with Google's safetensors on the CPU (label: cpu-tested,
2026-12-10): every tensor shape, then every payload (BF16 byte for byte, F32 as the widened
BF16 values, the patch embedding after the converter's reshape and permutation). Result:
**1,014 of 1,014 tensors identical**, 657 text tensors in the text file and 356 vision tensors
in the sidecar, plus `rope_freqs`, which the converter generates, with no unmapped or extra
tensor. The record is
[docs/models/medgemma-2-26b-a4b/artifacts/bf16-gguf-vs-safetensors.json](models/medgemma-2-26b-a4b/artifacts/bf16-gguf-vs-safetensors.json).

## Licence of the weights

HAI-DEF terms of use and prohibited use policy (link above). The extension does not
redistribute them and makes no clinical claim.
