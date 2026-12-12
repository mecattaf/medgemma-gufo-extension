# MedGemma 2 26B-A4B

Google's [MedGemma 2 26B-A4B IT](https://huggingface.co/google/medgemma-2-26B-A4B-it)
is a post-trained Gemma 4 26B-A4B: its model card states "no modifications to
the Gemma 4 base architecture". This engine is expected to serve it as it
serves the [26B-A4B](../gemma-4-26b-a4b/README.md), with no MedGemma-specific
engine code: the provider selects the GGUF by `general.architecture = gemma4`,
and every mode, option and serving feature described there is expected to
apply. That expectation is untested on a GPU (Status, below).

[Evaluation plan](EVAL.md) · [identities](artifacts/model-identities.json)

**Status.** Checked on the CPU only. The recorded GGUF headers of every file
below bind (`medgemma.medgemma_header`). ggml-org's BF16 file and sidecar
match Google's checkpoint byte for byte
([below](#checks-against-googles-files)). Its tokenizer, configuration and
chat template match Google's files. The engine renders the frozen evaluation
prompts as Google's template does (`medgemma.medgemma_prompts`).
`medgemma.artifact` passes on the BF16 file. No MedGemma weights have been
loaded on a GPU yet. Quality, image and speed numbers will follow the
[evaluation plan](EVAL.md).

## Files

Google publishes the checkpoint as BF16 safetensors (gated; two shards,
51.6 GB). The engine loads GGUF only, so the files to run are ggml-org's
conversions of that revision
([`ggml-org/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF),
revision `81e8c820`, converted from Google's revision `7b3cfd24`):

| File | Size | Attention, dense MLP, vocabulary head | Experts (gate/up, down) | Loads |
| --- | ---: | --- | --- | --- |
| `medgemma-2-26B-A4B-it-BF16.gguf` | 50.5 GB | BF16 | BF16, BF16 | Yes, by its header |
| `medgemma-2-26B-A4B-it-Q8_0.gguf` | 26.9 GB | Q8_0 | Q8_0, Q8_0 | Yes, by its header |
| `medgemma-2-26B-A4B-it-Q6_K.gguf` | 23.2 GB | Q8_0 | Q6_K, Q8_0 | Yes, by its header |
| `medgemma-2-26B-A4B-it-Q4_K_M.gguf` | 16.4 GB | Q8_0 | Q4_K, Q5_0 | Yes, by its header |
| `mmproj-medgemma-2-26B-A4B-it-BF16.gguf` | 1.19 GB | vision sidecar, BF16 | | Yes, by its header |
| `mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf` | 806 MB | vision sidecar, Q8_0 | | **No**: the encoder takes BF16 matrices |

Norms, the router and the expert scales are F32 in every file. "By its
header" means `medgemma.medgemma_header` binds the file's recorded metadata and
tensor table, at the published file size, through `Config::FromGguf`,
`ModelWeights::Bind` and the vision sidecar check; the payload was not read.
SHA-256 of every file: [identities](artifacts/model-identities.json).

**Planned precision: BF16**, with the BF16 sidecar. The
[evaluation plan](EVAL.md) qualifies it first, and it is the file this
page's contributor plans to serve. Neither has happened yet: no MedGemma file
has been loaded on a GPU. Q8_0 is the half-memory alternative.

Unsloth also converts MedGemma 2
([`unsloth/medgemma-2-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/medgemma-2-26B-A4B-it-GGUF),
revision `355d36e8`), including UD-Q4_K_XL, UD-Q6_K_XL and UD-Q8_K_XL, the
formats this engine's [26B-A4B page](../gemma-4-26b-a4b/README.md) qualifies
for Gemma 4. They are untested here: no header of theirs was recorded or
bound.

**BF16 is the highest precision this engine loads.** ggml-org's conversion
log shows every BF16 matrix of the checkpoint copied as BF16 and every norm,
router and scale widened to F32, which is exact. On upload, BF16 projections
and experts are rewritten as binary16, as for the BF16 layer of UD-Q8_K_XL:
every BF16 value from 2^-17 to 65504 in magnitude is exactly a binary16
value, smaller ones round to the binary16 subnormal grid (absolute error at
most 2^-25), and the load fails if one lies beyond 65504. The tied embedding
and vocabulary head stay BF16. Counted over the BF16 file ([EVAL.md](EVAL.md)
G0, [census](artifacts/bf16-gguf-vs-safetensors.json)), the rewritten tensors
hold 24.48 billion values. None exceeds 65504, and the largest magnitude is
1.40. 7,061,869 values (0.029%; at most 0.075% in any one tensor) lie below
2^-17, so at most 0.029% can round: one whose low mantissa bits are zero
converts exactly. 27,563 of them (at most 2^-25 in magnitude) become zero.
No value is exactly zero in the checkpoint.

Tensor names, shapes, the tokenizer's tokens, merges and scores, and the
attention, expert and rope metadata equal Gemma 4 26B-A4B's (Unsloth's
`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` at `c099eb48`). The files differ from
Gemma 4's in three places, none of which changes what the engine does:

- `tokenizer.ggml.eos_token_id` is `<eos>` (1) instead of `<turn|>` (106).
  Generation ends on `<eos>`, `<|tool_response>` and `<turn|>` either way.
- `<eos>` is typed as a control token. The tokenizer treats every
  end-of-generation token as control already.
- The chat template is Google's canonical Gemma 4 template (SHA-256
  `ae53464b`, the bytes of `google/gemma-4-26B-A4B-it`'s
  `chat_template.jinja`), not Unsloth's revision. It renders all 23 golden
  cases byte for byte as the qualified template
  ([report](artifacts/template-compare-medgemma-google-ae53464b.json)) and is
  qualified with it, so prompts render with the built-in template without a
  warning.

## Checks against Google's files

These checks read Google's gated files at `7b3cfd24`, fetched after
accepting the terms, together with ggml-org's BF16 file and BF16 sidecar at
`81e8c820`. They ran on the CPU on December 10, 2026. From the gated files,
this page and its artifacts store only configuration values that also appear
in the public GGUF files, plus digests and counts:
[weights](artifacts/bf16-gguf-vs-safetensors.json),
[configuration, tokenizer, template](artifacts/official-files-check.json).

| Check | Method | Result |
| --- | --- | --- |
| Weights | `tools/gguf_safetensors_compare.py` maps every tensor of the checkpoint by the rules of llama.cpp's Gemma 4 converter at `05446fd`, the commit ggml-org's `convert.log` names. That gives 657 text tensors to the BF16 file and 356 vision tensors to the sidecar, plus `rope_freqs`, which the converter generates. It compares every shape, then every payload: BF16 byte for byte, F32 as the BF16 values widened exactly, and the patch embedding after the converter's reshape and permutation. Full pass, 103.3 GB read. | **Identical: 1014 of 1014**, no unmapped or extra tensor |
| Configuration | `tools/medgemma_official_check.py`: 44 values of `config.json`, `generation_config.json` and `processor_config.json` against the GGUF keys. These cover layers, widths, heads, KV heads per layer, head sizes, the sliding pattern and window, 128 experts with top-8, the vocabulary, rope, epsilon, softcap, context, sampling and the vision tower. | 44 of 44 equal |
| Tokenizer | The GGUF's 262,144 tokens and 514,906 merges against `tokenizer.json`, entry by entry, plus the BOS, EOS, PAD, UNK and MASK ids | Identical. Google's `tokenizer.json` is byte-identical to Gemma 4's (`cc8d3a0c`), the file the tokenizer goldens were made with. |
| Tokenizer goldens | Hugging Face `tokenizers` 0.23.2 with Google's `tokenizer.json` on `tests/fixtures/tokenizer_goldens.json` | 19 of 19 equal the llama.cpp ids this engine is tested on; one entry is not valid UTF-8 |
| Engine on the BF16 file | `medgemma.artifact` with `GUFO_MEDGEMMA_MODEL` set: binds all 658 tensors, checks the 26B-A4B dimensions, runs the tokenizer goldens through this engine's tokenizer, and checks one BOS per rendered prompt and the template | Passes |
| Chat template | Google's `chat_template.jinja` against the GGUF's embedded template | Byte-identical (`ae53464b`), which is also Gemma 4 26B-A4B's template |
| Frozen prompts | `medgemma.medgemma_prompts`: the 21 E1-E3 prompts of the [evaluation plan](EVAL.md), rendered by this engine and by Google's template | 21 of 21 identical |

Against Google's public Gemma 4 26B-A4B files, MedGemma's configuration
differs only in these places:

- the image budget (`vision_soft_tokens_per_image` and the processor's
  `max_soft_tokens`: 1120 instead of 280);
- the audio feature extractor's padding fields (the 26B has no audio
  encoder);
- defaults that transformers 5.16.1 writes: empty sub-configurations, false
  quantization flags, and a `per_layer_config` restating the global layers'
  head size and KV heads.

`tokenizer_config.json` holds the same JSON. `generation_config.json`
differs only in `transformers_version`.

## Images

MedGemma 2 was trained and evaluated with 1120 soft tokens per 2D image and
70 per slice of a CT or MRI volume; its card recommends 70 or 140 per slice
for volumes and whole-slide images. This engine's default is Gemma 4's 280,
so pass the budget:

- 2D images (chest X-ray, dermatology, fundus, ECG, single pathology
  patches): `--image-tokens 1120`.
- Volumes as ordered slices: `--image-tokens 70` or `140`. The card's CT
  preprocessing (three Hounsfield-unit windows as RGB) is the caller's.

The budget is read once, when the model is loaded, and applies to every
request that process serves; a request cannot choose its own. One server
therefore cannot serve chest X-rays at 1120 and CT slices at 70. Mixed 2D and
volume use needs two launches, each holding its own copy of the weights
(47.0 GiB in BF16, 25.0 GiB in Q8_0; [Memory](#memory)), or one compromise
budget for both.

A 1120-token image costs four times a 280-token one in context and prefill.
Put images before the text, as the card does.

## Load and run

```sh
nix develop -c hf download ggml-org/medgemma-2-26B-A4B-it-GGUF \
  --revision 81e8c820099d82ce84cdc907dcc9618f9749e976 \
  --include medgemma-2-26B-A4B-it-BF16.gguf \
  mmproj-medgemma-2-26B-A4B-it-BF16.gguf \
  --local-dir models/medgemma-2-26b-a4b
nix build
MODEL=models/medgemma-2-26b-a4b/medgemma-2-26B-A4B-it-BF16.gguf
MMPROJ=models/medgemma-2-26b-a4b/mmproj-medgemma-2-26B-A4B-it-BF16.gguf
./result/bin/gufo prompt --model "$MODEL" --mmproj "$MMPROJ" \
  --image-tokens 1120 --image chest-xray.png -p "Describe this X-ray."
./result/bin/gufo serve llm --model "$MODEL" --mmproj "$MMPROJ" \
  --image-tokens 1120 --context 131072
```

Swap in the Q8_0 file for half the memory ([Memory](#memory)).
A decoded token reads about 3.8 billion parameters, 7.6 GB in BF16 and 4.0
GB in Q8_0. If decode is bound by memory traffic, BF16 therefore decodes at
about half the speed of Q8_0. That is an estimate from bytes read per token,
not a measurement; EVAL.md G9 measures both files.

Sampling defaults are Gemma's (temperature 1.0, top-p 0.95, top-k 64), the
values in the files' `general.sampling.*`. Thinking is off unless requested
(`<|think|>` in the system prompt, or the request's reasoning options).

**MTP.** There is no MedGemma drafter. The base model's
`mtp-gemma-4-26B-A4B-it.gguf` is expected to draft for it, as the
[26B-A4B page](../gemma-4-26b-a4b/README.md#other-quants) describes for
fine-tunes. That pairing is untested here: no drafter has been loaded with a
MedGemma file, and `medgemma.artifact` reports the drafter as unchecked. EVAL.md
G8 checks that greedy output with the drafter equals the target's alone and
reports the acceptance rate.

## Memory

Arithmetic from the files' tensor tables and this engine's cache layout,
not measured. GiB = 2^30 bytes.

Google's card states the validated context: "While the underlying Gemma 4
26B A4B architecture supports up to 256K total context, MedGemma 2
checkpoints are validated up to 128K tokens with typical `max_new_tokens`
generation budgets of 1,024-4,096 tokens for standard generation". This page
therefore sizes for `--context 131072`, as the example above uses. The files'
`context_length` of 262144 is the architecture's limit, beyond Google's
validation.

| Item | BF16 | Q8_0 |
| --- | ---: | ---: |
| Text weights (tensor payload; BF16 projections and experts become binary16 in place, same size) | 47.02 GiB | 25.00 GiB |
| of which experts / projections / embedding / F32 norms, router and scales | 42.54 / 3.06 / 1.37 / 0.04 GiB | |
| Vision sidecar (BF16; the Q8_0 sidecar does not load) | 1.11 GiB | 1.11 GiB |
| KV and rings, one session, `--context 131072` (Google's validated 128K) | 2.20 GiB | 2.20 GiB |
| **Total at 131072, one session, before scratch** | **50.3 GiB** | **28.3 GiB** |
| KV and rings, one session, `--context 262144` (the files' limit, beyond Google's validation) | 3.76 GiB | 3.76 GiB |
| Total at 262144, one session, before scratch | 51.9 GiB | 29.9 GiB |

How the KV rows come out (`Executor::CacheBytes`, `KeyWidths`, `RingSlots`):

- The 5 global layers keep every position in binary16. Their V is 2
  heads × 512 = 1024 values. Their K holds only the rotated dims, because
  keys derive from V on these layers: 2 heads × 2 × 64 rope pairs = 256
  values. That is 12,800 bytes per token over the five layers, 3.125 GiB at
  262144 tokens.
- The 25 sliding layers keep a ring of
  ⌈(1024 + 2048 + 16) / 256⌉ × 256 = 3328 slots (window, default prefill
  chunk and `kSplitRows`) of 8 heads × 256 for K and for V. That is 0.635
  GiB at any context of at least 3328 tokens.

Each further session adds its own KV. Not counted: the executor's scratch,
which grows with the prefill chunk and, through the global attention
partials, with the context. EVAL.md G9 measures the device peak.

## Your own conversion

To serve Google's files without a third-party conversion, convert the gated
checkpoint with llama.cpp's converter. ggml-org's files came from llama.cpp
commit `05446fd`; its Gemma 4 conversion code is unchanged since release
1.1.1 (`1579b025`), the llama.cpp reference Gufo pins.

```sh
# google/medgemma-2-26B-A4B-it at 7b3cfd24a9016d61812993108993b225c840f38e,
# downloaded after accepting the Health AI Developer Foundations terms.
python3 llama.cpp/convert_hf_to_gguf.py medgemma-2-26B-A4B-it \
  --outtype bf16 --model-name medgemma-2-26B-A4B-it \
  --outfile medgemma-2-26B-A4B-it-BF16.gguf
python3 llama.cpp/convert_hf_to_gguf.py medgemma-2-26B-A4B-it \
  --outtype bf16 --mmproj --model-name medgemma-2-26B-A4B-it \
  --outfile mmproj-medgemma-2-26B-A4B-it-BF16.gguf
```

It needs the 51.6 GB checkpoint and about 52 GB for the two outputs. It has
not been run for this page; its time and peak memory are not known.

## License and intended use

This extension's code is MIT licensed. MedGemma's weights are not: they are
provided under and subject to Google's
[Health AI Developer Foundations Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms)
and its Prohibited Use Policy. ggml-org publishes its conversions under the
same terms: the repository's license tag and every file's
`general.license.name` say `health-ai-developer-foundations`. This extension
does not ship, download or convert the weights. Read the terms before
downloading the official files or a conversion.

From the model card's intended use: "The outputs generated by MedGemma are
not intended to directly inform clinical diagnosis, patient management
decisions, treatment recommendations, clinical calculations or any other
direct clinical practice applications, including mental and behavioral
health applications." Nothing on this page measures clinical accuracy; the
[evaluation plan](EVAL.md) checks that this engine reproduces the checkpoint.

## Credits

The model and its card are Google's. The GGUF conversions are ggml-org's.
Unsloth's Gemma 4 26B-A4B GGUF is the control the header test compares with.
