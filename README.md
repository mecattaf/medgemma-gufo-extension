# MedGemma 2 26B-A4B for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that serves Google's
[MedGemma 2 26B-A4B-it](https://huggingface.co/google/medgemma-2-26B-A4B-it) with text and
image input on an AMD gfx1151 GPU (HIP), at BF16.

This is an independent port. It is not affiliated with or endorsed by Google. It is not a
medical device and makes no clinical claim: Google's model card says the outputs are not
intended to directly inform clinical diagnosis, patient management or treatment decisions.

> **Status.** Version 0.1.0. Everything here is labelled written, compiled, cpu-tested,
> measured or assumed. The GPU results are in [docs/QUALITY.md](docs/QUALITY.md); a cell that
> reads `not run` has not been run. Only Linux x86-64 with gfx1151 and Gufo 0.41.0
> (extension API 0.3.76) is targeted.

## The model directory

The extension takes a directory, not a file. It must hold exactly:

- `medgemma-2-26B-A4B-it-BF16.gguf` (the text model, BF16), and
- `mmproj-medgemma-2-26B-A4B-it-BF16.gguf` (the BF16 vision sidecar).

Pass it as `--model <dir>`. The artifact key is `manifest:medgemma-2-26B-A4B-it`. The
extension claims only a directory whose single non-`mmproj` GGUF has
`general.architecture = gemma4`, a `general.name` that identifies MedGemma 2 26B-A4B, and
file type BF16. A bare `.gguf` path is never claimed.

## Getting the weights

The extension ships no weights and has no download recipe; nothing is downloaded. The weights
are under Google's Health AI Developer Foundations terms. Accept them on Google's model page
`google/medgemma-2-26B-A4B-it`, then either:

1. convert Google's files to a BF16 GGUF and a BF16 mmproj with llama.cpp's
   `convert_hf_to_gguf.py` (commands in
   [docs/models/medgemma-2-26b-a4b/README.md](docs/models/medgemma-2-26b-a4b/README.md#your-own-conversion)), or
2. use a GGUF conversion whose sha256 values match [docs/WEIGHTS.md](docs/WEIGHTS.md).

Put both files in one directory.

## Install and run

```sh
gufo extension install https://github.com/mecattaf/medgemma-gufo-extension@<commit> --yes
gufo prompt --model <dir> -c 131072 --temperature 0 -n 128 -p "Describe pneumonia in two sentences."
gufo serve llm --model <dir> --context 131072
```

Both routes were run on the device: `gufo serve llm` with a text and an image request, and
`gufo prompt` with one text prompt (see [docs/QUALITY.md](docs/QUALITY.md)).

The server speaks the OpenAI chat completion API. A text request:

```sh
curl -s http://127.0.0.1:<port>/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Explain a type 2 myocardial infarction briefly."}]
}'
```

An image request puts the image before the text, as an `image_url` content part (a base64
data URL):

```json
{"messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,<...>"}},
  {"type": "text", "text": "Describe this chest X-ray."}]}]}
```

## Memory

Measured with `gufo serve llm` at a 131,072-token context, one session: 51.96 GiB of
GPU-visible memory after load, 52.53 GiB at peak during a text and an image request, and a
server resident size of 1.45 GiB (details and output directories in
[docs/QUALITY.md](docs/QUALITY.md), G9). The arithmetic estimate was about 51.2 GiB: weights
47.02 GiB, vision sidecar 1.11 GiB, KV and rings 2.20 GiB, scratch 0.85 GiB.

## Limits

- Fixed image budget of 1120 soft tokens per image (Google's default); there are no options.
- No drafting (MTP): MedGemma has no drafter. The engine's drafter code is carried from the
  engine this extension vendors and is unreachable.
- BF16 only. Projections and experts are rewritten to binary16 at upload; the embedding stays
  BF16. The check of that rewrite is in the model card.
- A forward of more than 16 rows (prompt prefill) feeds the projections binary16 activations;
  decode keeps FP32 activations. In this mixture-of-experts model that difference can tip a
  router near-tie, so a prompt prefilled in one forward may route a few tokens through other
  experts than an FP32 reference does. G4 fails on one of three prompts for that reason; the
  measurement is in [docs/QUALITY.md](docs/QUALITY.md#g4-on-e1-chads).
- Volumes as 70-token slices, multi-image prompts and audio are not supported or not tested.

## Relation to the gemma4 extension

The engine is vendored from
[franzmoca/gemma4-gufo-extension](https://github.com/franzmoca/gemma4-gufo-extension) at
`5a6a986e480a8bc79c46a46a7f641b2c66d7fc4f` (0.3.0, MIT), with credit in
[NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Names are changed
(namespace, targets, tests, tool dialect id) so both extensions load in one process; every
difference is in `VENDORED.md`.

The key is `manifest:medgemma-2-26B-A4B-it` on a directory because `gguf:gemma4` belongs to
the gemma4 extension. Keeping to directories means a bare Gemma 4 `.gguf` is never ambiguous
between the two. The precedent is a directory-rooted key in another registered extension.

## Model card and checks

[docs/models/medgemma-2-26b-a4b/README.md](docs/models/medgemma-2-26b-a4b/README.md) holds the
file table, the byte comparison against Google's checkpoint and the CPU checks;
[EVAL.md](docs/models/medgemma-2-26b-a4b/EVAL.md) holds the frozen gates.

## Tests

`ctest -L medgemma -LE gpu` runs the CPU tests. `medgemma.artifact` needs
`GUFO_MEDGEMMA_MODEL` set to the BF16 GGUF.

## License

Source: MIT ([LICENSE](LICENSE)). Third-party code: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Weights: Google's Health AI Developer Foundations terms, not redistributed.
