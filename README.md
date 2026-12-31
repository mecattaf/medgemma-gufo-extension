# MedGemma 2 26B-A4B for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that serves Google's
[MedGemma 2 26B-A4B-it](https://huggingface.co/google/medgemma-2-26B-A4B-it) with text and
image input on an AMD gfx1151 GPU (HIP), in two forms: BF16 and Q8_0.

This is an independent port. It is not affiliated with or endorsed by Google. It is not a
medical device and makes no clinical claim: Google's model card says the outputs are not
intended to directly inform clinical diagnosis, patient management or treatment decisions.

> **0.2.4** declares extension API 0.3.111 or later, with no upper bound, so later 0.3 Gufo revisions
> accept it. The code is unchanged from 0.2.2, which checks raw token IDs and rejects zero KV head
> counts. Both GGUF variants and the projector are pinned in [models.lock.json](models.lock.json).
> It was built and [benchmarked](docs/BENCHMARKS.md) with Gufo 0.46.0 (API 0.3.154) on gfx1151. It includes Gufo experimental
> headers, which Gufo may change. If one breaks the build, a later release fixes it.
> The SDK build needs ICU and hipBLAS. The reference tool also uses OpenMP.
> [Device results](docs/QUALITY.md) are from earlier releases on Gufo 0.41.0.

## Two forms

| Form | Model id | Text file | Sidecar |
| --- | --- | --- | --- |
| BF16 (exact weights) | `medgemma-2-26B-A4B-it` | `medgemma-2-26B-A4B-it-BF16.gguf` | `mmproj-medgemma-2-26B-A4B-it-BF16.gguf` |
| Q8_0 (daily use) | `medgemma-2-26B-A4B-it-Q8_0` | `medgemma-2-26B-A4B-it-Q8_0.gguf` | `mmproj-medgemma-2-26B-A4B-it-BF16.gguf` |

Both are served by one provider, `medgemma2`, with one artifact key,
`manifest:medgemma-2-26B-A4B-it`, because both are the same kind of artifact: a model directory.
The id a loaded model reports is the file's `general.name` for BF16 and `general.name` followed
by `-Q8_0` for Q8_0.

**Which to choose.** Use Q8_0 for daily use: it decoded 48.5 tokens/s (median of three, idle
host) against 28.1 tokens/s for BF16 (one run, under CPU load), and it takes 30.5 GiB of
GPU-visible memory at peak against 52.5 GiB. Q8_0 is ggml-org's quantization of the BF16 file,
not Google's bytes (see [docs/WEIGHTS.md](docs/WEIGHTS.md)). Keep BF16 when you need the weights
exactly as Google published them. Measurements and their output directories are in
[docs/QUALITY.md](docs/QUALITY.md).

## The model directory

The extension takes a directory, not a file. Pass it as `--model <dir>`. It must hold exactly one
text GGUF and one vision sidecar.

- BF16 form: `medgemma-2-26B-A4B-it-BF16.gguf` and `mmproj-medgemma-2-26B-A4B-it-BF16.gguf`.
- Q8_0 form: `medgemma-2-26B-A4B-it-Q8_0.gguf` **with the BF16 sidecar**
  `mmproj-medgemma-2-26B-A4B-it-BF16.gguf`.

The Q8_0 sidecar (`mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf`) is not supported: it stores Q8_0 and
F16 matrices, and the vision encoder loads BF16 matrices only. A directory that holds it fails to
load with a message that names the BF16 sidecar. Do not put it in the directory.

The extension claims only a directory whose single non-`mmproj` GGUF has
`general.architecture = gemma4`, a `general.name` that identifies MedGemma 2 26B-A4B, and file
type BF16 or Q8_0. Other quantizations (Q6_K, Q4_K_M) are not claimed, and a bare `.gguf` path is
never claimed.

## Getting the weights

The extension ships no weights. They are
under Google's Health AI Developer Foundations terms. Accept them on Google's model page
`google/medgemma-2-26B-A4B-it`, then do one of these:

1. let Gufo download the pinned ggml-org files: `gufo model install medgemma-2-26b-a4b-it` (BF16)
   or `gufo model install medgemma-2-26b-a4b-it-q8_0`,
2. convert Google's files to a BF16 GGUF and a BF16 mmproj with llama.cpp's
   `convert_hf_to_gguf.py` (commands in
   [docs/models/medgemma-2-26b-a4b/README.md](docs/models/medgemma-2-26b-a4b/README.md#your-own-conversion)), or
3. use a GGUF conversion whose sha256 values match [docs/WEIGHTS.md](docs/WEIGHTS.md), which
   lists the BF16 pair and the Q8_0 text file.

Put the text file and the BF16 sidecar in one directory. No Q8_0 recipe is given here and the
extension does not redistribute any weights.

## Install and run

```sh
gufo extension install https://github.com/mecattaf/medgemma-gufo-extension@<commit> --yes
gufo prompt --model <dir> -c 131072 --temperature 0 -n 128 -p "Describe pneumonia in two sentences."
gufo serve llm --model <dir> --context 131072
```

Both routes were run on the device with the BF16 form: `gufo serve llm` with a text and an image
request, and `gufo prompt` with one text prompt. The Q8_0 form was run through `gufo serve llm`
with a text and an image request (see [docs/QUALITY.md](docs/QUALITY.md)).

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

BF16, measured with `gufo serve llm` at a 131,072-token context, one session: 51.96 GiB of
GPU-visible memory after load, 52.53 GiB at peak during a text and an image request, and a
server resident size of 1.45 GiB (details and output directories in
[docs/QUALITY.md](docs/QUALITY.md), G9). The arithmetic estimate was about 51.2 GiB: weights
47.02 GiB, vision sidecar 1.11 GiB, KV and rings 2.20 GiB, scratch 0.85 GiB.

Q8_0, measured the same way: 29.88 GiB of GPU-visible memory after load, 30.46 GiB at peak
during a text and an image request, and a server resident size of 1.46 GiB (details in
[docs/QUALITY.md](docs/QUALITY.md), Q-G9). The arithmetic estimate was about 30.5 GiB: weights
25.0 GiB, BF16 sidecar 1.11 GiB, KV and rings 2.20 GiB, scratch 0.85 GiB, plus 1.3 GiB, the
amount by which the BF16 measurement exceeded its own estimate. The sidecar stays BF16 in this
form, which costs 0.36 GiB more than the Q8_0 sidecar would.

## Limits

- Fixed image budget of 1120 soft tokens per image (Google's default); there are no options.
- No drafting (MTP): MedGemma has no drafter. The engine's drafter code is carried from the
  engine this extension vendors and is unreachable.
- BF16 and Q8_0 only; Q6_K and Q4_K_M are not claimed. In the BF16 form projections and experts
  are rewritten to binary16 at upload and the embedding stays BF16 (the check of that rewrite is
  in the model card). Q8_0 blocks are uploaded as stored.
- The Q8_0 form is served with the BF16 vision sidecar; the Q8_0 sidecar is not supported.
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
`GUFO_MEDGEMMA_MODEL` set to a BF16 or Q8_0 text GGUF.

## License

Source: MIT ([LICENSE](LICENSE)). Third-party code: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Weights, both forms: Google's Health AI Developer Foundations terms, not redistributed.
