# Hardware-run helpers

Inputs and scripts for the on-device checks in
`docs/models/medgemma-2-26b-a4b/EVAL.md`. Nothing here is built or installed.

- `e1_long_text.py`: renders the frozen `e1-long` case (the eight-turn
  conversation of `tests/fixtures/long_conversation.txt`) with Google's
  `chat_template.jinja` as `tools/medgemma_prompt_cases.py` does, requires the
  rendering's SHA-256 to equal the frozen digest in
  `tests/fixtures/medgemma-2-26b-a4b/eval_prompt_renders.json`, and writes it
  without its leading `<bos>` for `medgemma_reference_probe --text`, which adds
  the BOS itself.
- `e1-long.i32`: that conversation's token ids (little-endian int32), for
  `--tokens-in` (reference) and `--tokens` (GPU probes). 1542 tokens, 6168
  bytes, SHA-256
  `755c1cc9e9ef29f6f344c067f44aceec555346d5aa8d5ca510f5cac8d34c4ce8`, one BOS
  at the start. Written by `medgemma_reference_probe --text` from the
  rendering above with this engine's tokenizer, on the CPU, over the BF16 GGUF
  (template of `google/medgemma-2-26B-A4B-it` at `7b3cfd24`, SHA-256
  `ae53464b...`). 1542 is the count the 26B-A4B page records for the same
  conversation with the same tokenizer.
- `compare_blocks.py`: `tools/compare_logits.py`'s metrics computed a block
  of rows at a time (it fits in 16 GiB for the 1542-row conversation), plus
  the G3 top-1 listing and an optional per-layer residual comparison
  (`medgemma_reference_probe --trace-out` against `medgemma_gpu_probe
  --taps-out`).
- `serve_smoke.py`: the E3 smoke requests of `eval/prompts.json` against a
  running `gufo serve`, greedy, one JSON line per request with the G6 checks.
