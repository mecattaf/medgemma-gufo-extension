# Quality and measurements

Status: 0.1.0, GPU evidence not yet recorded. A result cell reading `not run` means the check
has not been run; nothing in this file is estimated into a result. The gates and their limits
are the frozen ones in [models/medgemma-2-26b-a4b/EVAL.md](models/medgemma-2-26b-a4b/EVAL.md);
a limit never moves to accept a result, and a relaxed gate is reported with its measured
numbers.

Label column: written (code or text exists), compiled (builds), cpu-tested (ran on the CPU),
measured (ran on the device, with its output directory), assumed (not checked).

Reference R1: this extension's scalar CPU reference (`medgemma_reference_probe --half-kv`,
FP32 activations) over the same BF16 file, which is byte-identical to Google's weights
(1,014 of 1,014 tensors, see [WEIGHTS.md](WEIGHTS.md)). Configuration: BF16 file and sidecar,
context 131,072, image budget 1120.

## Gates

| Id | Check | Limit | Label | Result | Output directory |
| --- | --- | --- | --- | --- | --- |
| G3 | GPU decode (`--chunk 1`) vs R1 on `e1-genoa`, `e1-mi-types` | mean KL <= 1e-4; top-1 identical apart from listed routing near-ties | written | not run | not run |
| G4 | GPU one-call prefill vs R1 on the same prompts | mean KL <= 1e-3 | written | not run | not run |
| G5 | Image parity at 1120 against R1 fed the reference encoder's embeddings | none on a first run; reported | written | not run | not run |
| Serve smoke | One text request, then one image request, through `gufo serve llm` on the model directory | both complete | written | not run | not run |
| G9 | Memory (peak GPU-visible memory, RSS), time to first token, decode tokens per second | reported | written | not run | not run |

Memory estimate for comparison: about 51.2 GiB at 131,072 tokens, label assumed (arithmetic,
not measured).

## Checked on the CPU

| Check | Label | Result |
| --- | --- | --- |
| BF16 file and sidecar vs Google's checkpoint, every tensor | cpu-tested | 1,014 of 1,014 identical (2026-12-10) |
| G0: no value above 65504; share below 2^-17 | cpu-tested | none above; 0.029% below 2^-17 |
| G2b: tokenizer and `medgemma.artifact` on the BF16 file | cpu-tested | pass |
| Chat template renders the 23 golden cases | cpu-tested | 23 of 23 |
| 21 frozen prompts rendered as Google's template | cpu-tested | 21 of 21 identical |

## Not run

- Transformers reference R2 (about 52 GB of RAM) and E4 task agreement (G7).
- Q8_0 file (not served by this extension).
- MTP (no drafter; the engine's drafter code is unreachable).
- Multi-image prompts and volumes (70-token slices).
- The 1542-token conversation (`e1-long`) and the other E1 prompts, unless a row above says
  otherwise.
- Clinical accuracy and safety behaviour: not covered at all.
