# Quality and measurements

Status: 0.1.0 (BF16) and 0.2.0 (adds Q8_0, see the last section). GPU evidence for 0.1.0 recorded on
2026-12-13. The cause of the 0.1.0 G4 miss, G5 and the `gufo prompt` route were measured later the
same day, after the 0.1.0 tag, with the same build; only this documentation changed. A cell reading
`not run` means the check has not been run; nothing in this file is estimated into a result. The gates and their limits are
the frozen ones in [models/medgemma-2-26b-a4b/EVAL.md](models/medgemma-2-26b-a4b/EVAL.md); a limit
never moves to accept a result, and a missed gate is reported with its measured numbers.

Label column: written (code or text exists), compiled (builds), cpu-tested (ran on the CPU),
measured (ran on the device, with its output directory), assumed (not checked).

Platform of every measurement: AMD Ryzen AI Max (gfx1151 iGPU), 128 GB unified memory, Linux
7.4.0-rc6 x86-64, Gufo 0.41.0 (extension API 0.3.76), module built by `gufo extension install`
from this repository at `b35218e` (the engine source is unchanged since). Model directory: the BF16
GGUF and BF16 sidecar of [WEIGHTS.md](WEIGHTS.md), read over the network. Context 131,072 for
serving; image budget 1120.

Output directories are named by their run (the GPU job kit writes one per job). Copies of their
small files, with local paths replaced by `<model-dir>`, `<work>` and the like, are in
[`artifacts/gpu-0.1.0/`](artifacts/gpu-0.1.0/); the logit files themselves are not stored.

Reference R1: this extension's scalar CPU reference (`medgemma_reference_probe --half-kv`, FP32
activations) over the same BF16 file, which is byte-identical to Google's weights (1,014 of 1,014
tensors, see [WEIGHTS.md](WEIGHTS.md)). R1 was captured for `e1-genoa` and `e1-mi-types` (output
`med2-r1-e1-20261213T001118Z`, BF16 sha256 read back equal to the pinned one) and for `e1-chads`
(output `med2-r1-e1-20261213T013232Z`).

## Gates

| Id | Check | Limit | Label | Result | Output directory |
| --- | --- | --- | --- | --- | --- |
| G3 | GPU decode (`--chunk 1`) vs R1 on `e1-genoa`, `e1-mi-types`, `e1-chads` | mean KL <= 1e-4; top-1 identical apart from listed routing near-ties | measured | **pass** on all three: mean KL 1.717e-05, 3.586e-07, 3.636e-07; top-1 22/22, 33/33, 33/33, no near-ties to list | `med2-gpu-5-serve-parity-20261213T034418Z/parity` |
| G4 | GPU one-call prefill vs R1 on the same prompts | mean KL <= 1e-3 | measured | **pass on 2 of 3, fail on `e1-chads`**: `e1-genoa` 1.914e-05, `e1-mi-types` 7.353e-05, `e1-chads` **1.062e-02**; top-1 identical on every row of all three (22/22, 33/33, 33/33). Cause measured: binary16-activation noise of the prefill GEMMs decides a router near-tie (layer 2, row 23, experts 66 and 85, margin 1.9e-4); not a code defect. See "G4 on e1-chads" below | `med2-gpu-5-serve-parity-20261213T034418Z/parity`; cause: `med2-gpu-6-g5-prefill-diag-20261213T055745Z/diag` |
| G5 | Image parity at 1120 against R1 fed the reference encoder's embeddings | none on a first run; reported, then frozen | measured | **reported** (first BF16 run, so no limit to pass or fail): mean KL **4.504e-02** over the 48 stored rows (16 prompt rows after the image, 32 generated), max 0.778, top-1 47/48. Split: the 16 prompt rows, computed in the one 1131-row prefill forward, 1.349e-01; the 32 decoded rows 1.21e-04. Encoder: worst-row cosine 0.999806, relative RMS 2.617e-03. Frozen as the limit for later runs (EVAL.md, note of 2026-12-13). See "G5" below | `med2-gpu-6-g5-prefill-diag-20261213T055745Z/g5`, `med2-g5-ref2-20261213T064436Z` |
| CLI route | `gufo prompt --model <dir> -c 131072 --temperature 0 -n 128`, one text prompt, module installed from this source | completes | measured | **pass**: 28 prompt and 128 generated tokens, a coherent answer on the chest X-ray findings of lobar pneumonia, rc 0 | `med2-gpu-6-g5-prefill-diag-20261213T055745Z/prompt` |
| Serve smoke | One text request, then one image request, through `gufo serve llm` on the model directory | both complete | measured | **pass**: `s01-chat` HTTP 200, finish `stop`, 26 prompt and 27 generated tokens; `s09-image-1120` (CC0 chest X-ray) HTTP 200, finish `stop`, 1131 prompt and 123 generated tokens, a PA chest X-ray described; no raw control strings in either answer | `med2-gpu-5-serve-parity-20261213T034418Z/serve` |
| G9 | Memory, time to first token, decode tokens per second | reported | measured | see "Memory and speed" | `med2-gpu-5-serve-parity-20261213T034418Z/serve` |
| Kernels | The engine's GPU kernel tripwires (`attention_ops`, `kernel_ops`, `moe_ops`, `projection_ops` tests) | pass | measured | 4 of 4 pass | `med2-gpu-5-serve-parity-20261213T034418Z/ops` |

Per-prompt detail (rows, mean and max KL, top-1): `artifacts/gpu-0.1.0/parity.summary.txt` and
`parity.<id>-<mode>.json`.

### G4 on e1-chads

The miss comes from two adjacent rows. Per-row KL of the one-call prefill against R1: rows 23 and
24 (the full stop that ends the user message, and the end-of-turn token) at 6.05e-02 and
2.847e-01, row 28 at 4.47e-03, every other row at or below 4.6e-04. Without rows 23 and 24 the
mean is 1.7e-04. The top-1 token is the same as R1's on every row, and decode of the same tokens
(G3) matches R1 at 3.6e-07. The limit is not loosened: G4 stays failed on this prompt.

**Cause, measured on 2026-12-13 after the release, with the same build** (no code changed; device
job `med2-gpu-6-g5-prefill-diag-20261213T055745Z`, part `diag`; CPU jobs
`med2-g4diag-a-20261213T055747Z`, `med2-g4diag-b-20261213T061859Z` and
`med2-g5-ref2-20261213T064436Z` (forced routing); numbers in
[`artifacts/gpu-0.1.0-g4-g5/`](artifacts/gpu-0.1.0-g4-g5/)):

1. **Only forwards of more than 16 rows differ.** The same 33 tokens prefilled in forwards of 16
   or 8 rows give logits and per-layer residuals bitwise identical to decode (mean KL 3.636e-07).
   The one-call prefill is deterministic: a repeat in the same load, and the 0.1.0 parity run, are
   bitwise identical to it.
2. **Above 16 rows every projection reads binary16 activations.** For this mixture-of-experts
   model the engine always runs prefill through its binary16-activation GEMMs (Q/K/V, attention
   output, dense MLP and routed experts; the router stays FP32), while decode and forwards of up
   to 16 rows keep FP32 activations. This is the vendored engine's design, unchanged here. Its
   cost shows at the first tap: after layer 0 every row's residual stream is about 1e-4 away from
   R1 (relative L2; row 23 9.96e-05, row 24 1.36e-04, median of the other rows 1.50e-04), where
   decode is about 1e-6 away (1.21e-06, 1.04e-06, 9.95e-07).
3. **That noise decides a routing near-tie in layer 2 for row 23.** R1's router ranks expert 66
   8th (logit 2.77980) and expert 85 9th (2.77961) for row 23 in layer 2: a margin of 1.9e-4,
   the third smallest of the prompt's 990 row-layer margins. On the device row 23 takes expert 85
   instead. Its residual after layer 2 then sits 3.33e-02 from R1, against a median of 1.9e-04 and
   a maximum of 3.5e-04 for the other rows.
4. **Row 24 follows through attention, then through its own near-tie.** Row 24 has no near-tie in
   layers 2 to 4 (its 8th-to-9th margins there: 0.0086, 0.107, 0.29), but it attends to row 23,
   and its residual leaves R1 in layer 3 (5.06e-03) and layer 4 (8.0e-03). In layer 5 its own
   near-tie (expert 33 against 9, margin 1.8e-3) resolves to 9, and the residual reaches 2.98e-02.
   Both rows then take further alternative experts in later layers (row 23 in layers 3, 4, 8, 15,
   18, 25, 26, 29; row 24 in layers 8, 25, 27, 29), ending 0.105 and 0.145 away from R1 after
   layer 29.
5. **No layer computes a wrong value.** Each device layer was replayed on the CPU from the
   device's own input to it (its tap of the previous layer). In exact FP32 arithmetic the replay
   reproduces the device's output for rows 23 and 24 to at most 3.7e-04 in layers 0 to 28 and
   7.1e-04 in layer 29, the same as for the other rows (one other row, 27, differs by 0.17 in
   layer 29, where the replay and the device resolve a near-tie differently), and it takes the
   device's routing, including expert 85 for row 23 in layer 2. The flip is decided by the input the layer receives,
   not by the layer's arithmetic. A replay of the decode taps takes R1's routing on every row and
   layer.
6. **Forcing that one choice reproduces the departure.** The CPU twin in exact FP32 arithmetic
   (equal to R1 without forcing), with only row 23's layer-2 choice forced from expert 66 to 85,
   follows the device's rows 23 and 24 to within the device's own noise through layer 6 (residual
   distance to the device 1.3e-04 to 2.0e-04 for both rows, against a median of 1.7e-04 to 2.3e-04 for the other
   rows). Row 24's choice of expert 9 in layer 5 then happens without being forced: forcing it as
   well gives a bitwise identical result. Later near-ties (row 23 in layer 8) separate the twin from
   the device again, and its mean KL against R1 ends at 2.16e-02.
7. **The size of the G4 number on this prompt is a matter of which near-ties the noise lands on.**
   A CPU twin of R1 that rounds every projection input to binary16 and keeps everything else exact
   resolves 28 near-ties differently from R1, but not the one in layer 2 for row 23. Its mean KL
   against R1 is 4.19e-02 (rows 7, 16 to 21, 23, 24, 26 and 28 above 1e-3), larger than the
   device's.
   Row 28's miss on the device (4.47e-03) is the same in the twin (4.74e-03; a near-tie in layer 28
   with a margin of 4.8e-7).

Verdict: the G4 miss on `e1-chads` is the numeric effect of the documented precision choice
(binary16 activations in the prefill GEMMs above 16 rows), amplified by router near-ties of this
mixture-of-experts model. It is not a defect in the shipped code, and no code changes. It still
fails the frozen limit and is reported as a failure. A prompt that is prefilled in one forward can
therefore route a few tokens through different experts than decode of the same tokens would.

### G5 on the sample chest X-ray

Measured after the tag with the same build. The image is the CC0 PA chest X-ray from the serve
smoke, prepared at 1776x1440 (1110 image rows at the 1120 budget).

- **Encoder.** The HIP vision encoder's 1110 rows against the scalar reference encoder's: worst-row
  cosine 0.999806, relative RMS 2.617e-03, max abs difference 0.126.
- **Text model.** The GPU image prompt (1131 tokens, prefilled in one forward) generated 32 greedy
  tokens ("This is a posterior-anterior (PA) chest X-ray. The image shows the lungs, heart, and
  surrounding structures. The lungs appear clear, with"); its logits were stored for the 16 prompt
  rows after the image and the 32 generated rows. R1 (`--half-kv`) read the same 1163 tokens with
  the reference encoder's rows in place of the image (8 min 21 s on the CPU).
- **Result.** Mean KL(R1 || GPU) over the 48 rows: **4.504e-02**; max 0.778 (position 1115, the
  first row after the image); top-1 identical on 47 of 48 rows (position 1122: R1 prefers token
  6395 by 1.84 logits, the GPU token 107 by 0.49). R1's top-1 equals every one of the 32 tokens the
  GPU generated. The 16 prompt rows, computed in the one 1131-row prefill forward with binary16
  activations, carry the number (mean 1.349e-01); the 32 decoded rows, each one row per forward
  with FP32 activations over that prefilled cache, sit at 1.21e-04 (max 1.75e-03). Whether the
  prompt rows' excess is the same routing effect as in "G4 on e1-chads" is likely but not measured:
  no per-layer taps were taken for the image prompt.
- **Gate.** EVAL.md gives G5 no limit before its first BF16 run, so this run is reported, not passed
  or failed, and its value is frozen there as the limit for later runs and for the Q8_0 file.
  For context only, EVAL.md cites 0.029 for Gemma 4 UD-Q4_K_XL at 260 tokens.

Files: `artifacts/gpu-0.1.0-g4-g5/g5.*` and `g5ref.*`.

### A defect found on the device and fixed before these numbers

The first parity run (output `med2-gpu-2-parity-20261213T024544Z`, engine as vendored) returned
one-call prefill logits that were zero past the first row. The BF16 file keeps its tied vocabulary
head in BF16 on the device, and the batched and prefill GEMMs skip BF16 without writing their
output, so any forward asking for logits on more than one row (teacher-forced prefill, several
sessions decoding together) left them unwritten. Single-row decode, and so ordinary serving with
one session, were not affected (G3 in that run equals G3 above to every digit). Fixed in
`b35218e`: such rows take the one-row BF16 GEMV each (`hip/executor.cpp`, listed in
`VENDORED.md`). Every number above is from the fixed build.

## Memory and speed

One measurement each, not a median of three. The job ran while the host's CPU-only lane was busy
(load average about 29 at its start), so speed figures were measured under CPU load.

| Quantity | Value | Source |
| --- | --- | --- |
| GPU-visible memory after load, `gufo serve llm`, context 131,072, one session, RAM continuation cache off | 51.96 GiB (55,792,373,760 B of GTT) | `serve.env.txt` |
| Peak GPU-visible memory during the text, image and speed requests (sampled each second) | 52.53 GiB (56,407,388,160 B) | `serve.gtt_peak.txt` |
| Server peak resident memory (VmHWM) | 1.45 GiB (1,525,360 KiB) | `serve.env.txt` |
| Load to ready, weights read cold over the network | 490 s | `serve.env.txt`, `serve.serve.log` |
| Time to first token, text, 25 prompt tokens (streamed, greedy) | 0.14 s | `serve.speed.json` |
| Time to first token, image at 1120, 1138 prompt tokens including encoding | 1.60 s | `serve.speed.json` |
| Decode, text (after the first token, 56 tokens) | 28.1 tokens/s (server: 28.6) | `serve.speed.json` |
| Decode, image prompt (128 tokens) | 27.5 tokens/s (server: 27.7) | `serve.speed.json` |
| Prefill rate reported by the server, image prompt | 746 tokens/s | `serve.speed.json` |

The `gufo prompt` run (CLI route, after the tag, same build) loaded the model in 505 s (cold
read over the network), prefilled 28 tokens at 84.5 tokens/s and decoded 128 at 26.2 tokens/s,
with a peak of 52.0 GiB GPU-visible memory over the whole job (55,839,805,440 B); the host's
CPU-only lane was busy during that job, so its speed is not a clean figure
(`med2-gpu-6-g5-prefill-diag-20261213T055745Z/prompt`).

For comparison, the arithmetic estimate was about 51.2 GiB (weights 47.02, sidecar 1.11, KV and
rings 2.20, scratch 0.85).

## Checked on the CPU

| Check | Label | Result |
| --- | --- | --- |
| BF16 file and sidecar vs Google's checkpoint, every tensor | cpu-tested | 1,014 of 1,014 identical (2026-12-10) |
| G0: no value above 65504; share below 2^-17 | cpu-tested | none above; 0.029% below 2^-17 |
| G2b: tokenizer and `medgemma.artifact` on the BF16 file | cpu-tested | pass |
| Chat template renders the 23 golden cases | cpu-tested | 23 of 23 |
| 21 frozen prompts rendered as Google's template | cpu-tested | 21 of 21 identical |
| CPU tests at `b35218e` (`ctest -R '^medgemma\.'`, no device visible), including `medgemma.model_dir` and `medgemma.artifact` on the BF16 file | cpu-tested | 13 of 13 CPU tests pass; the GPU-labelled tests were not run there |

## Not run

- The per-layer cause of the G5 prompt rows' excess (no taps were taken for the image prompt), and
  G5 at the other image budgets and on more than one image.
- `e1-anion-gap`, `e1-pubmed-style` and the 1542-token conversation `e1-long` for G3 and G4 (their
  R1 references were not captured), and the bulk-prefill part of G4.
- The other ten E3 smoke requests (G6): thinking, tool calls, JSON, multi-turn, stop strings, long
  output, 70-token images.
- Transformers reference R2 (about 52 GB of RAM) and E4 task agreement (G7).
- Q8_0 file: not served by 0.1.0; measured for 0.2.0, see the section below.
- MTP (no drafter; the engine's drafter code is unreachable).
- Multi-image prompts and volumes (70-token slices).
- Repeated speed measurements on an idle host.
- Clinical accuracy and safety behaviour: not covered at all.

# 0.2.0: Q8_0 form

Release 0.2.0 serves the Q8_0 text file with the BF16 sidecar. The BF16 column is copied from the
0.1.0 results above. The new gates Q-S1 and Q-IMG, and the information items Q-X1 and Q-X2, are
defined in the note of 2026-12-13 in [EVAL.md](models/medgemma-2-26b-a4b/EVAL.md); the limits
below were written before any Q8_0 result and did not move. Reference for Q8_0 is R1-Q8, the
scalar CPU reference over the Q8_0 file (`medgemma_reference_probe --half-kv`, FP32 activations,
exact Q8_0 dequantization); llama.cpp is not a gate (information only, Q-X2).

Platform of every Q8_0 measurement: as for 0.1.0 (gfx1151, Linux 7.4.0-rc6, Gufo 0.41.0, extension
API 0.3.76), module built by `gufo extension install` from the development head `6d170ed`, whose
sources, tests and manifest are identical to this release's (only documentation differs). Model
directory: `medgemma-2-26B-A4B-it-Q8_0.gguf` (sha256 `277c033e...b251b213`, read back equal to the
pin) and the BF16 sidecar of [WEIGHTS.md](WEIGHTS.md), the text file on local NVMe. Context 131,072
for serving; image budget 1120. Copies of the small output files, with local paths replaced, are in
[`artifacts/gpu-0.2.0/`](artifacts/gpu-0.2.0/).

Output directories (one per GPU-kit job):

- `medq8-gpu-1-serve-parity-20261213T071100Z`: parts `serve`, `parity`, `ops`. The CPU-only lane was
  busy during this job (`overlap` marker), so its speed figures are not used for Q-S1.
- `medq8-gpu-2-speed-20261213T072421Z`: the speed requests alone (no `overlap` marker; load average
  24.7 at the start, decaying from the CPU job that had just ended), plus a 128-token decode
  timing of the engine without HTTP.
- `medq8-r1-e1-20261213T062641Z` (CPU): R1-Q8 for the three prompts; token files byte-identical to
  0.1.0's.
- `medq8-g3diag-20261213T071610Z` (CPU): the routing analysis of the Q-G3 and Q-G4 misses (below).
- `medq8-llama-e1-20261213T065059Z` (CPU): Q-X2.
- `medq8-g5-encoder-20261213T071111Z` (CPU): the scalar reference vision encoder's rows for the
  sample chest X-ray at 1120 (the BF16 sidecar, as for BF16).
- `medq8-gpu-3-image-parity-20261213T072510Z`: Q-G5, GPU part (HIP encoder, image prompt, greedy
  generation and teacher-forced logits).
- `medq8-g5-reference-20261213T073311Z` (CPU): Q-G5, R1-Q8 over the 1163 tokens of the GPU image
  prompt with the reference encoder's rows, and the comparison.

## Gates, 0.2.0

| Id | Check | Reference | Limit | BF16 (0.1.0) | Q8_0 | Output directory |
| --- | --- | --- | --- | --- | --- | --- |
| Q-G1 | Q8_0 header binds; directory with Q8_0 text and BF16 sidecar is claimed; Q8_0 sidecar rejected; Q4_K_M and Q6_K text not claimed | CPU tests | pass | pass (BF16 only) | **pass** (cpu-tested): 13 of 13 CPU tests, `medgemma.artifact` on the Q8_0 file, `medgemma.model_dir` claims the directory (id `medgemma-2-26B-A4B-it-Q8_0`) and rejects the Q8_0 sidecar with the remedy message, file types 15 and 18 rejected | `artifacts/gpu-0.2.0/cpu.ctest.log` |
| Q-G3 | GPU decode (`--chunk 1`), three prompts | R1-Q8 | mean KL <= 1e-4 per prompt; greedy ids identical apart from routing near-ties, each listed | 1.717e-05, 3.586e-07, 3.636e-07; 22/22, 33/33, 33/33 | **pass on 2 of 3, fail on `e1-chads`**: `e1-genoa` 4.984e-07 (22/22), `e1-mi-types` 9.513e-05 (33/33), `e1-chads` **4.569e-02** (32/33; position 24: R1 101, GPU 108). Cause measured: a router near-tie, the smallest of the prompt's 990 margins (layer 6, row 6, 2.1e-05); not a code defect. See "Q-G3 and Q-G4 on e1-chads" | `medq8-gpu-1-serve-parity-20261213T071100Z/parity`; cause: `medq8-g3diag-20261213T071610Z` |
| Q-G4 | GPU one-call prefill, three prompts | R1-Q8 | mean KL <= 1e-3 per prompt; greedy ids reported | 1.914e-05, 7.353e-05, **1.062e-02 (failed)**; 22/22, 33/33, 33/33 | **pass on 2 of 3, fail on `e1-chads`**: `e1-genoa` 8.524e-06 (22/22), `e1-mi-types` 9.457e-05 (33/33), `e1-chads` **5.218e-02** (31/33; positions 8 and 24). The largest rows are those of the decode miss; see below | `medq8-gpu-1-serve-parity-20261213T071100Z/parity` |
| Q-IMG | one image request through `gufo serve llm` (CC0 chest X-ray at 1120), after one text request | none | both HTTP 200 with finish `stop`; image prompt 1131 tokens as on BF16; the answer describes a chest X-ray; no raw control strings | pass | **pass**: `s01-chat` HTTP 200, `stop`, 26 prompt and 27 generated tokens; `s09-image-1120` HTTP 200, `stop`, 1131 prompt and 104 generated tokens, "This is a posterior-anterior (PA) chest X-ray. ..."; no raw control strings; served id `medgemma-2-26B-A4B-it-Q8_0` | `medq8-gpu-1-serve-parity-20261213T071100Z/serve` |
| Q-S1 | decode tokens/s after the first token, 0.1.0's text speed request, median of three, host idle | none | **>= 36.0 tokens/s** (1.28 x 28.1); expected 44 to 46 | 28.1 (one run, under CPU load) | **pass: 48.5** (runs 44.1, 48.5, 48.6; server-reported 44.9, 49.4, 49.5) | `medq8-gpu-2-speed-20261213T072421Z/serve` |
| Q-G9 | prefill tokens/s (image prompt), time to first token text and image, GPU-visible memory after load and peak, server VmHWM, load to ready | none | reported beside BF16 | see the table below | see the table below | `medq8-gpu-2-speed-20261213T072421Z`, `medq8-gpu-1-serve-parity-20261213T071100Z/serve` |
| Q-G5 | image parity at 1120 against R1-Q8 fed the reference encoder's rows | R1-Q8 + `vision::Reference` | mean KL <= 4.505e-02 (the BF16 value, frozen) | 4.504e-02 (reported, then frozen) | **pass: 2.100e-02** over the 48 stored rows, max 0.522, top-1 47/48; prompt rows after the image (one-call prefill) 6.276e-02, decoded rows 1.207e-04; R1-Q8's argmax equals all 32 generated tokens. Encoder: worst-row cosine 0.999806, relative RMS 2.617e-03 (the same sidecar and image as BF16, same figures). See "Q-G5" below | `medq8-gpu-3-image-parity-20261213T072510Z`, `medq8-g5-reference-20261213T073311Z` |
| Q-X1 | R1-Q8 against R1-BF16 on the same tokens (what quantization costs) | none | reported; plausibility band: ggml-org's published 0.0748 | n/a | information: mean KL(BF16 \|\| Q8_0) 3.984e-02, 3.334e-02, 1.364e-01; greedy ids equal 19/22, 32/33, 29/33 | `medq8-r1-e1-20261213T062641Z` and 0.1.0's R1 |
| Q-X2 | llama.cpp CPU teacher-forced logits on the same file and tokens against R1-Q8 | none | reported, no limit | n/a | information: mean KL 6.93e-02, 3.46e-02, 9.21e-02; top-1 18/22, 31/33, 30/33 | `medq8-llama-e1-20261213T065059Z` |
| Kernels | the engine's four GPU kernel tripwire tests | none | pass | 4 of 4 | **4 of 4 pass** | `medq8-gpu-1-serve-parity-20261213T071100Z/ops` |

Prompt order in every cell: `e1-genoa`, `e1-mi-types`, `e1-chads`. Per-prompt detail:
`artifacts/gpu-0.2.0/parity.summary.txt` and `parity.<id>-<mode>.json`.

### Q-G3 and Q-G4 on e1-chads

The limits are not loosened: Q-G3 and Q-G4 stay failed on `e1-chads`. What was measured
(`medq8-g3diag-20261213T071610Z`; numbers in `artifacts/gpu-0.2.0/diag.analysis-e1-chads.txt` and
`diag.analysis-e1-mi-types.txt`; the tool is the 0.1.0 follow-up's `g4diag`, source in
[`artifacts/gpu-0.1.0-g4-g5/tools/`](artifacts/gpu-0.1.0-g4-g5/tools/), analysis script
`artifacts/gpu-0.2.0/medq8-g3analyze.py`):

1. **The tool reproduces R1-Q8 exactly.** Its FP32 forward over the Q8_0 file gives logits
   identical to R1-Q8 on both prompts (KL 0, largest logit difference 0).
2. **No device layer computes a wrong value.** Each layer of the GPU decode run, replayed in exact
   FP32 on the CPU from the device's own input to it, reproduces the device's output to at most
   4.5e-04 relative L2 (median 8.8e-07 over rows and layers), on both prompts.
3. **The departure is one routing near-tie.** Through layer 5 the decode residual stays within
   1.2e-04 of R1-Q8 on every row. In layer 6, row 6, R1-Q8 ranks expert 37 eighth and expert 18
   ninth, 2.1e-05 apart: the smallest of the prompt's 990 layer-row margins. The device's input
   to that layer differs from R1-Q8's by the noise above, and the exact layer on that input takes
   expert 18. Row 6 moves to 2.2e-02 from R1-Q8 and the later rows follow through attention, with
   further flips on wider margins as the residuals drift (34 layer-row differences in all). The
   one greedy id that differs (position 24) comes after that chain.
4. **The same thing happens on `e1-mi-types`, below the limit.** Its smallest margin of 990 is in
   layer 10, row 14 (3.3e-05, experts 6 and 124); the device takes the other expert there too.
   Its logits stay at mean KL 9.5e-05, top-1 33/33.
5. **Prefill.** The one-call prefill was not run with per-layer taps, so its routing was not
   replayed. Its largest rows on `e1-chads` (24, 18, 21) are the largest rows of the decode miss
   (24, 18, 21), and its mean KL is of the same size (5.2e-02 against 4.6e-02), which points to
   the same near-tie; that is inferred, not measured.

Compared with BF16: the BF16 miss was in prefill only (rows 23 and 24, a layer-2 near-tie of
margin 1.9e-04 tipped by the binary16 activations of the prefill GEMMs; decode passed at
3.6e-07). The Q8_0 file has its own router margins, and its smallest one on `e1-chads` (2.1e-05)
is about ten times narrower, so it is tipped by the decode path's FP32 rounding differences as
well. The per-row pattern is not the same as BF16's (rows 24, 18, 21 here; 23 and 24 there).

### Q-G5 on the sample chest X-ray

Same method and image as the BF16 G5 above (`artifacts/gpu-0.2.0/g5ref.g5-compare.json`,
`g5ref.g5-split.txt`, `g5.g5.log`): the HIP encoder's rows match the scalar reference encoder's
(worst-row cosine 0.999806, relative RMS 2.617e-03, as for BF16, since the sidecar is the same
file); the GPU prefilled the 1131-token image prompt in 460.6 ms and generated 32 tokens greedily
("This is a posterior-anterior (PA) chest X-ray. ..."); R1-Q8, fed the reference encoder's rows at
the image positions, ran the 1163 tokens in 362 s.

| Rows | How computed | Q8_0 mean KL (max) | BF16 mean KL (max) |
| --- | --- | --- | --- |
| all 48 stored rows (positions 1115 to 1162) | | **2.100e-02** (0.522) | 4.504e-02 (0.778) |
| 16 prompt rows after the image | the one 1131-row binary16-activation prefill | 6.276e-02 (0.522) | 1.349e-01 (0.778) |
| 32 decoded rows | one row per forward | 1.207e-04 (1.13e-03) | 1.21e-04 (1.75e-03) |

The limit is the frozen BF16 value 4.505e-02; Q8_0 passes it. Top-1 differs on one prompt row
(position 1125: R1-Q8 token 1 by a margin of 2.69, the GPU token 107), as BF16 differed on one
(position 1122). As for BF16, the excess sits in the prefill rows; its per-layer cause was not
measured.

## Memory and speed, 0.2.0

| Quantity | BF16 (0.1.0, measured) | Q8_0 (measured) | Q8_0 source |
| --- | --- | --- | --- |
| Decode, text (after the first token, 57 tokens) | 28.1 tokens/s (one run, under CPU load) | **48.5 tokens/s** (median of three: 44.1, 48.5, 48.6) | `speed.serve.serve.speed.json` |
| Decode, image prompt (128 tokens) | 27.5 tokens/s | 46.4 tokens/s (median of three) | `speed.serve.serve.speed.json` |
| Decode, engine without HTTP (128 tokens from depth 0, one per call) | not run | 47.2 tokens/s | `speed.probe.probe-rate.txt` |
| Decode, text, while the CPU-only lane was busy | 28.1 | 41.1 tokens/s (median of three) | `serve.serve.speed.json` |
| Prefill rate reported by the server, image prompt (1138 tokens) | 746 tokens/s | 814 tokens/s (median of three: 784, 824, 814) | `speed.serve.serve.speed.json` |
| Time to first token, text, 25 prompt tokens | 0.14 s | 0.074 s (median; first request after load 0.164 s) | `speed.serve.serve.speed.json` |
| Time to first token, image at 1120 (includes encoding) | 1.60 s | 1.48 s (median; first 1.54 s) | `speed.serve.serve.speed.json` |
| GPU-visible memory after load, context 131,072, one session | 51.96 GiB | **29.88 GiB** (32,083,603,456 B of GTT) | `serve.env.txt` |
| Peak GPU-visible memory during the text, image and speed requests | 52.53 GiB | **30.46 GiB** (32,702,238,720 B) | `serve.gtt_peak.txt` |
| Server peak resident memory (VmHWM) | 1.45 GiB | 1.46 GiB (1,533,032 KiB) | `serve.env.txt` |
| Load to ready | 490 s (cold, network) | 36.4 s (first load, text file on local NVMe); 7.2 s (file in page cache) | `serve.env.txt`, `speed.serve.env.txt` |

The arithmetic estimate for Q8_0 was about 30.5 GiB (weights 25.0, BF16 sidecar 1.11, KV and rings
2.20, scratch 0.85, plus 1.3 GiB for the amount by which the BF16 measurement exceeded its own
estimate); the measured peak is 30.46 GiB. The Q8_0 decode rate is near the figure the vendored
engine's documentation gives for Gemma 4 26B-A4B in UD-Q8_K_XL (46.0 tokens/s over HTTP). The BF16 speed figures are
single runs under CPU load and are not a like-for-like comparison; the idle-host BF16 rate was not
measured. Platform profile during the Q-S1 run: `balanced`, GPU performance level `auto`
(`speed.host.txt`); nothing was changed.

## Not run, 0.2.0

- Q4_K_M and Q6_K files (not claimed by the extension).
- The Q8_0 vision sidecar (not supported).
- The `gufo prompt` route on the Q8_0 file (the same runner as `gufo serve llm`).
- Per-layer taps of the one-call prefill on Q8_0, so the prefill routing was not replayed.
- MTP (see the drafter paragraph below).
- Transformers reference R2.
- E4 task agreement.
- Multi-image prompts.
- `e1-anion-gap`, `e1-pubmed-style` and `e1-long`, the 1542-token conversation.
- The other ten E3 smoke requests.
- An idle-host speed median for BF16.
- Clinical accuracy and safety behaviour: not covered at all.

## Drafter

No drafter file exists for MedGemma 2 26B-A4B: neither `ggml-org/medgemma-2-26B-A4B-it-GGUF` at
the pinned revision nor `unsloth/medgemma-2-26B-A4B-it-GGUF` lists an `mtp-*.gguf` (file lists read
2026-12-13). The engine this extension vendors drafts with a `gemma4-assistant` GGUF, and its
documentation says fine-tunes can draft with the base model's drafter at an acceptance that depends
on how far the fine-tune moved; the loader only requires the same vocabulary and target width,
which MedGemma keeps. That code is carried in this extension, compiled and unreachable (there is no
drafter option and `speculative` is empty). Whether Gemma 4's drafter is accepted often enough on
MedGemma to be worth exposing is unmeasured; 0.2.0 does nothing about it.
