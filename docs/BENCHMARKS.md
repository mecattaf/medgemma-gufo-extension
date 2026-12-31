# medgemma 0.2.4 benchmarks: MedGemma 2 26B-A4B-it Q8_0

Measured with Gufo's `model-bench` (`tools/bench/model-bench.py`) over HTTP, on
one Strix Halo host, with the extension built into Gufo from this
repository's Git source at the measured commit. The results are in
[benchmarks.json](benchmarks.json) and the configuration in
[artifacts/bench.json](artifacts/bench.json). Positive gain favours Gufo.
**TODO** means unmeasured.

- **Model:** `medgemma-2-26b-a4b-it-q8_0`: the Q8_0 text GGUF and the BF16
  vision projector of `ggml-org/medgemma-2-26B-A4B-it-GGUF` at `81e8c820`
  (pinned in `models.lock.json`), installed with `gufo model install` onto
  the host's local NVMe disk. Every request is text only; the projector is
  loaded but no image is sent.
- **Settings:** greedy (temperature 0), seed 1, `--think off`, one session
  (one server with `--sessions 4` for every row of the concurrency table), no
  drafter.
- **Gufo:** v0.46.0 (`bfb658d4`, extension API 0.3.154), built with Nix, the
  extension added as a module by `withExtensionModules`. The extension needed
  no source change for this Gufo version.
- **Extension:** `medgemma=0.2.4@fd3bbc5cf34e9c73d7ebabfa22e272aaabc1b399`.
  The release commit differs from it only in the benchmarks files,
  `artifacts/bench.json`, the charts and Markdown.
- **Host:** AMD Ryzen AI MAX+ 395 with Radeon 8060S (gfx1151, 40 CUs), 125 GiB
  LPDDR5X unified memory, Linux 7.4.0, ROCm 10.1.0, power profile `balanced`.
  All tables ran on 2026-12-31, one after another, nothing else on the GPU
  (no other Gufo or llama.cpp server was running and the host's model proxy
  listed no loaded model before the run). The GPU edge temperature was 49 to
  52 C at the start and end of the run; the tables did not wait for a lower
  idle temperature. Other jobs ran on the host's CPU at times, and its load
  was not recorded. No download was running.
- **Repetitions:** one discarded warm-up, then three timed repetitions
  (mean ± sd) for every row.
- **Not measured:** the llama.cpp reference (its columns say TODO), depths
  above 32,768 (the GGUF's context length is 262,144 and the extension
  documents 131,072), concurrency above 4, the BF16 model, image requests,
  quality. A depth is a cached prefix of synthetic text, so the extension's
  prefix reuse is part of the numbers.

## Single user, autoregressive

pp2048 / tg128; depth is the cached prefix in tokens. The pp column is the
prefill rate of the 2,048-token turn that follows the cached prefix. The
context was 35,456 tokens.

<!-- bench:single-ar -->
| MedGemma 2 26B-A4B-it Q8_0 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3351.31 ± 40.52 | TODO | TODO | 46.29 ± 0.02 | TODO | TODO |
| 16,384 | 2721.99 ± 27.31 | TODO | TODO | 44.38 ± 0.01 | TODO | TODO |
| 32,768 | 2159.85 ± 44.19 | TODO | TODO | 42.71 ± 0.01 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt, tg128, context 4096 per user. Every session is
prefilled before the timed decode; the table sums the individual request
decode rates.

<!-- bench:multi-ar -->
| MedGemma 2 26B-A4B-it Q8_0 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 46.77 | TODO | TODO |
| 2 | 83.73 | TODO | TODO |
| 4 | 139.48 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Loading time

One session, context 35,456 tokens. Cold model files to HTTP readiness: the
file pages were dropped with `echo 3 > /proc/sys/vm/drop_caches` before each
launch, and the files were read from local NVMe (three launches). Libraries
and the module were not cold.

<!-- bench:loading -->
| MedGemma 2 26B-A4B-it Q8_0<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| Q8_0 | 6.50 ± 0.08 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

Peak device-global HIP memory in use (`hipMemGetInfo`, total minus free,
sampled every 250 ms) while the workload ran, autoregressive, context 35,456
tokens, one session, the BF16 projector loaded.

<!-- bench:memory -->
| MedGemma 2 26B-A4B-it Q8_0 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 31.71 | TODO | TODO |
| 16K prefix, pp4096 + tg128 | 33.33 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)
