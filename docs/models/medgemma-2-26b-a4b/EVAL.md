# MedGemma 2 26B-A4B evaluation plan

Frozen on 2026-12-10, before any MedGemma run on this engine. A gate changes
only by a dated note below the table that says why; a result never moves its
own limit, and a reference is never adjusted to accept a candidate.

**Question.** Does this engine reproduce the MedGemma 2 26B-A4B checkpoint? It
is not a clinical evaluation: the card publishes no text-benchmark numbers
for the 26B (its MedQA table covers the 4B), and no accuracy here is a
claim about medical use.

**Files.** Primary: ggml-org's BF16 GGUF and BF16 vision sidecar (the
highest precision the engine loads); secondary: Q8_0. Q6_K and Q4_K_M are
reported if time allows, against Q8_0. Every file is identified by its
SHA-256 ([identities](artifacts/model-identities.json)); a run records the
hash it read.

**Inputs** ([eval/prompts.json](eval/prompts.json), SHA-256
`99f9ce16beb00367e7e942f1885910a910902b27738444b774f8ac4b5548e52b`):

- E1, text parity: the gemma4 extension's 26B-A4B quality page's 22-token chat prompt, its 1542-token
  conversation (`tests/fixtures/long_conversation.txt`) and four medical
  prompts.
- E2, image parity: the card's CC0 chest X-ray (2412 × 1956, by URL and
  SHA-256) at 1120 and 280 soft tokens, and three copies at 70; 96
  teacher-forced positions from `<image|>`.
- E3, smoke: twelve requests (chat, system prompt, thinking, a reasoning
  budget, a FHIR tool call and its result, JSON, two turns, images at 1120
  and 70, a stop check, a long answer).
- E4, task agreement: 50 MedQA-USMLE and 50 PubMedQA items chosen by the
  seeded rule in the prompt file, once each dataset is pinned and its
  licence checked.

**References.**

- R1: this extension's scalar CPU reference over the same GGUF
  (`gufo_medgemma_reference`, FP32 activations), the arbiter of the gemma4 extension's 26B-A4B
  QUALITY page. Over the BF16 file it reads the BF16 weights directly, so it
  also covers the load-time binary16 rewrite.
- R2: transformers 5.17.0, BF16, on Google's safetensors at `7b3cfd24`
  (gated), for E3 and E4. It needs about 52 GB of RAM.
- R3: ggml-org's published KL of its quants against the BF16 file (Q8_0
  0.0748, Q6_K 0.1031, Q4_K_M 0.1678 on PubMedQA and MedQA), as a
  plausibility band only.
- llama.cpp is not a reference: the gemma4 extension's 26B-A4B quality page measures its Q8_1
  activations at KL 0.42 on text.

## Gates

| Id | Check | Reference | Limit | Where |
| --- | --- | --- | --- | --- |
| G0 | BF16 values per tensor: count above 65504 (the load would fail), count and share below 2^-17 (rounded by the binary16 rewrite) | the BF16 GGUF's payload | none above 65504; the share below 2^-17 is reported | CPU, needs the file |
| G1 | Headers of every file bind; the Q8_0 sidecar is rejected | recorded headers | pass | CPU, `medgemma.medgemma_header` (passes) |
| G2 | Chat template renders the 23 golden cases as the qualified template | `chat_template_hf_goldens.json` | 23 of 23 | CPU, `tools/template_compare.py` (23 of 23) |
| G2b | Tokenizer: the GGUF's tokens and merges equal Google's `tokenizer.json`; `medgemma.artifact` passes on the BF16 file | official tokenizer; llama.cpp goldens | identical; pass | CPU, needs the files |
| G3 | GPU decode vs R1 on E1, BF16 and Q8_0 | R1 | mean KL ≤ 1e-4; top-1 identical apart from routing near-ties, each one listed | GPU |
| G4 | GPU prefill vs R1 on E1; bulk prefill of the 1542-token conversation vs exact rows | R1 | mean KL ≤ 1e-3; bulk ≤ 0.06 | GPU |
| G5 | Image E2 vs R1 fed the reference encoder's embeddings | R1 + `vision::Reference` | set from the first BF16 measurement at 1120, then frozen here (Gemma 4 UD-Q4_K_XL at 260 tokens: 0.029, as context only) | GPU |
| G6 | Smoke E3: all twelve complete; thoughts and tool calls parse; generation stops at `<turn|>` or `<eos>` | none | 12 of 12; a raw `<channel|>` only under a reasoning budget (known limit) | GPU |
| G7 | Task agreement E4: answer agreement of BF16 and Q8_0 with R2, with 95% intervals | R2 | reported, no limit | GPU and R2 |
| G8 | MTP with the base model's drafter: greedy IDs identical with and without it; acceptance | target-only decoding | identical; acceptance reported | GPU |
| G9 | Speed and memory: decode tok/s after the first token, time to first token, peak device memory; median of three, BF16 and Q8_0 | none | reported, no comparison with other models' figures | GPU |

G3 and G4 use the gemma4 extension's 26B-A4B quality page's limits. Decode at FP32 activations has
matched R1 there to 1e-6 order (UD-Q8_K_XL: mean KL 8.8e-7), so a G3 miss
beyond the near-tie band would point at a difference the headers do not
show.

Note, 2026-12-10: the CPU part of step 1 of the order below has run. No gate
or limit changed. G0 passes: no value above 65504, and 0.029% of the
rewritten values lie below 2^-17. G2b passes: tokens and merges are
identical to Google's `tokenizer.json`, and `medgemma.artifact` passes on the
BF16 file. The byte comparison finds all 1014 tensors identical to Google's
checkpoint. Results are on the [model card](README.md#checks-against-googles-files).
"Lie below 2^-17" bounds the rounded values: one whose low mantissa bits are
zero converts exactly, so at most 0.029% round.

Note, 2026-12-10, after review; no gate or limit changed:

- The **Question** paragraph says the card publishes no text-benchmark
  numbers for the 26B. That is too broad. The card has no MedQA or PubMedQA
  numbers for the 26B (that table covers the 4B), but it does report the 26B
  on agentic tool use (MedAgentBench, AgentEHR, ClinSeek-Bench, MedCalc-Bench
  Verified), grounded clinical QA, EHR question answering (EHRQA,
  EHRNoteQA) and clinical summarization. None of those is a gate here.
- G4 keeps the gemma4 extension's 26B-A4B quality page's prefill limit, mean KL ≤ 1e-3. That page
  records that another fine-tune's Q4_K_M and Q6_K files exceed it (0.013 and
  0.0026). If MedGemma's BF16 or Q8_0 file misses it, the miss is reported as
  a failure with its per-layer cause, as that page does, and the limit is not
  loosened.

Note, 2026-12-11, after a second review; no limit changed, and no run has
happened yet:

- G5 has no limit before its first BF16 run, so that run cannot fail it.
  On the first BF16 run G5 is therefore reported, like G7 and G9, not
  passed or failed. The value it measures at 1120 is then frozen here, in a
  dated note, as the limit for later runs and for the Q8_0 file.
- G3 and G4 against R1 are computed per E1 prompt with
  `medgemma_reference_probe` (R1, `--half-kv`), `medgemma_gpu_probe` on the same
  tokens (`--chunk 1` for decode, one chunk for prefill) and
  `tools/compare_logits.py`. The five one-message prompts render their own
  tokens (`--chat`); the probes do not render a multi-turn conversation, so
  the 1542-token conversation's tokens are supplied (`--tokens-in`,
  `--tokens`). `medgemma.target` is not the G3 arbiter: it compares only the
  22-token prompt, and it fails on any top-1 difference, where G3 lists
  routing near-ties.
- The shipped image probes take one image per prompt
  (`medgemma_vision_generate_probe --image`, `medgemma_reference_probe
  --image-embd`), so the three-image E2 case at 70 cannot be measured against
  R1 with them. Until a probe takes several images, that case is reported as
  not measured; G5 is not narrowed by this note.
- 2026-12-13, G5 frozen. The first BF16 G5 run at 1120 (sample CC0 chest
  X-ray, 1110 image rows, 48 stored rows: 16 prompt rows after the image and
  32 generated) measured mean KL(R1 || GPU) 4.5041e-02, top-1 47/48. The G5
  limit for later runs, and for the Q8_0 file, is therefore mean KL
  <= 4.505e-02 on that case (the measurement rounded up at the fourth
  significant digit). Detail in [../../QUALITY.md](../../QUALITY.md#g5-on-the-sample-chest-x-ray).

## Note, 2026-12-13 (release 0.2.0, Q8_0)

No existing gate or limit changes. This note adds two gates and names two comparisons, all for
the Q8_0 text file (`medgemma-2-26B-A4B-it-Q8_0.gguf`, served with the BF16 sidecar; the Q8_0
sidecar is not supported). It is written before any Q8_0 device result.

- **R1 for the Q8_0 file** is this extension's scalar CPU reference over the Q8_0 file
  (`medgemma_reference_probe --half-kv`, FP32 activations, exact Q8_0 dequantization), as the
  R1 entry above already says for "the same GGUF". It is called R1-Q8 below; R1 over the BF16
  file is R1-BF16. G3 and G4 for the Q8_0 file use the limits in the table above against R1-Q8,
  on the same three E1 prompts and token files as BF16. G3 and G4 are not renamed.
- **Q-S1, speed gate (new).** Decode tokens per second after the first token, measured with the
  0.1.0 text speed request through `gufo serve llm`, median of three, on an idle host (no
  overlapping job). Limit: at least 36.0 tokens/s (1.28 times the BF16 figure of 28.1). Expected
  44 to 46, taken from the gemma4 extension's figure of 46.0 for its UD-Q8_K_XL file. Below 36.0
  the cause is found before 0.2.0 is filed. The BF16 figure was one run under CPU load, so this
  limit is against a conservative baseline.
- **Q-IMG, image request (new).** One image request through `gufo serve llm` (the CC0 chest X-ray
  at 1120 soft tokens), after one text request, on the Q8_0 text file with the BF16 sidecar. Pass
  means both requests return HTTP 200 with finish `stop`, the image prompt is 1131 tokens as on
  BF16, the answer describes a chest X-ray, and no raw control string appears.
- **Q-X1 (information, no limit).** R1-Q8 against R1-BF16 on the same tokens: what quantization
  costs. ggml-org's published Q8_0 KL of 0.0748 (R3) is the plausibility band.
- **Q-X2 (information, no limit).** llama.cpp CPU teacher-forced logits on the same Q8_0 file
  and tokens against R1-Q8. llama.cpp remains not a reference and not a gate, for the reason
  stated under References.
- G5 on the Q8_0 file uses the value frozen from the BF16 measurement if one was frozen;
  otherwise it is not run.

## Order

1. CPU, once Google's files and the BF16 GGUF are available: G0, G2b, and
   the byte comparison of the BF16 GGUF with Google's safetensors (shapes of
   every tensor, bytes of every BF16 matrix), which shows the GGUF carries the
   official weights.
2. GPU: load BF16 with the BF16 sidecar, then G6, G3, G4, G5, G8, G9;
   repeat G3, G4 and G9 on Q8_0.
3. R2 and G7 where 52 GB of RAM is free.

## Not covered

Clinical accuracy, safety behaviour, audio (the 26B has no audio encoder),
volumes beyond three slices, whole-slide images, and multi-image prompts
beyond E2.
