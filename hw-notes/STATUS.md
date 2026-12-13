# STATUS, medgemma-q8 (branch q8)

## Hardware round, 2026-12-13 (hardware agent)

Base: public main 1e9cdd6 (two docs-only commits after v0.1.0) merged into q8 (0d4cca0, docs only); no v0.1.1 exists.
Staged build used for every device job: `$W/medgemma-q8` at 6d170ed (`staged-head.txt`), module store `medgemma-q8.modules-1`.
Sources, tests and manifest are identical between 6d170ed and the q8 head (only docs/README/CHANGELOG/hw-notes changed).

| Item | Label | Result | Kit output dir (`$K/out/`) |
|---|---|---|---|
| Serve load, s01-chat, s09-image-1120 (Q-IMG) | measured | pass; served id medgemma-2-26B-A4B-it-Q8_0; load 36.4 s | medq8-gpu-1-serve-parity-20261213T071100Z/serve |
| Q-G3 decode vs R1-Q8 | measured | 4.984e-07, 9.513e-05, **4.569e-02 FAIL (e1-chads)** | .../parity |
| Q-G4 prefill vs R1-Q8 | measured | 8.524e-06, 9.457e-05, **5.218e-02 FAIL (e1-chads)** | .../parity |
| Q-G3/Q-G4 cause | measured (CPU) | router near-tie L6 row 6, margin 2.12e-05 (rank 1/990); device layers replay to <= 4.5e-04 | medq8-g3diag-20261213T071610Z; $W/medgemma-q8.gpu/diag/analysis-*.txt |
| Kernel tripwires | measured | 4/4 pass | .../ops |
| Q-S1 idle speed | measured | 48.49 tok/s median (44.05, 48.49, 48.59): PASS (>= 36.0); probe 47.15 | medq8-gpu-2-speed-20261213T072421Z |
| Q-G9 memory | measured | GTT after load 29.88 GiB, peak 30.46 GiB, VmHWM 1.46 GiB | gpu-1 serve |
| Q-G5 encoder reference rows | cpu-tested | ref.g4ve written (12:51 wall, 3.2 GB RSS) | medq8-g5-encoder-20261213T071111Z |
| Q-G5 GPU + reference | measured | 2.100e-02 over 48 rows (limit 4.505e-02): PASS; prefill rows 6.276e-02, decode rows 1.207e-04; top-1 47/48 | medq8-gpu-3-image-parity-20261213T072510Z, medq8-g5-reference-20261213T073311Z; split $W/medgemma-q8.gpu/diag/g5-split.txt |

| Release | published | public main d919589 = tag v0.2.0 (annotated 26db173); tree = q8 26fadbc minus hw-notes; digest sha256:c3dc6e80156aa46e1957f7a0214fbf4008842d6007c6a88e1d8c05b5771b6ed0 (clean clone) | |
| URL install from the tag into an empty store | measured | rc 0, 49 s (`$W/medgemma-q8.url-smoke`) | |
| URL smoke (evidence d) | measured | ready 9 s, id medgemma-2-26B-A4B-it-Q8_0, text `stop`, 39 tokens at 46.3 tok/s; copies in hw-notes/results/url-smoke-0.2.0/ (figures are in PR 91's body, not yet in the public docs: put them in the next release's docs) | medq8-url-smoke-20261213T074141Z |
| Registry | filed | PR 91 branch add-medgemma-0.1.0 at 7e67e3d (releases newest first: 0.2.0 then 0.1.0; docs/registry-entry-0.2.0.json lists them oldest first, the registry check requires newest first); check and verify pass; CI check pass; title and body updated | |

Device time used by family medq8: 770 s (kit `used.medq8`), about 11 minutes of the 60 budgeted.

Payloads added: `medq8-g3diag.sh` (CPU lane, runs the follow-up's g4diag binary copied to `$W/medgemma-q8.gpu/diag/`,
sha256 3e44c6c9..., source sha256 equal to docs/artifacts/gpu-0.1.0-g4-g5/tools/g4diag.cpp) and `medq8-g3analyze.py`.

## Integration (P4)

Head of branch q8 when the build and tests below ran: `879f1480119e59dbcd7e18b3a450c4dcfe498072` (the commit that adds this file follows it; `git ls-remote dev q8` shows the final head).
Merged: q8-engine (be26f90), q8-docs (119f0c6), q8-ref (54a2003), plus one fix in hw-notes (serve_smoke sends the reported model id).
Base: **based on v0.1.0; recheck before publishing.** `git ls-remote --tags` of the public repo shows only v0.1.0 (2026-12-13 08:05) and
medgemma-followup.md says "no release 0.1.1". If v0.1.1 appears: `git fetch origin --tags && git merge v0.1.1`, keep both CHANGELOG entries and both
VENDORED sections, version stays 0.2.0, rebuild, and rerun `medq8-r1-e1` only if reference.cpp or its inputs changed.

## For the hardware agent, first

- Nothing from P1, P2 or P3 is left undone on the CPU side. Not run anywhere: every device payload, Q-G3, Q-G4, Q-IMG, Q-S1, Q-G9, Q-G5, url-smoke.
- Fixed here: `medq8-serve_smoke.py` posted `"model": "medgemma"` (Gufo 0.41.0 answers 404 for any id but the served one). It now takes `--model`,
  and `medq8-gpu-1-serve-parity.sh` passes the id read from `/v1/models` (fallback `medgemma-2-26B-A4B-it-Q8_0`). Copies in `$K/payloads/` updated and byte-equal.
- Staged tree `$W/medgemma-q8` is the branch at the head named in `$W/medgemma-q8.staged-head.txt` (a hw-notes-only commit may follow it; sources are identical).
  Build dir `$W/medgemma-q8.build` (all 30 manifest targets built), module store `$W/medgemma-q8.modules-1` (medgemma 0.2.0 installed). Use `MODN=2` for a new head.
- The 0.2.0 Q8_0 sidecar link in `MD` points at the Library copy of the BF16 sidecar: do not evict `gufoext-medgemma-2-26b-a4b-it-bf16-gguf`.

## Labels

| Item | Label | Where |
|---|---|---|
| Sources of 0.2.0 (probe, served id, sidecar remedy, manifest) | written, compiled (all 30 targets, HIP included, 50 s, -j24, peak 9.1 GB), cpu-tested | `$W/medgemma-q8.logs/q8-integrate-{configure,build}-20261213T070704.log` |
| CPU ctest `-L cpu -LE 'gpu\|hip\|npu' -R '^medgemma\.'` | cpu-tested: 13/13 passed, 0 failed; `medgemma.artifact` ran on the Q8_0 file (not skipped), `medgemma.model_dir` claimed MD (served id `medgemma-2-26B-A4B-it-Q8_0`) and rejected the Q8_0 sidecar with the remedy | `q8-integrate-ctest-cpu-20261213T080811.log` |
| `gufo extension install` into the empty store, `gufo diagnose --section extensions` | cpu-tested (no model load): lists `medgemma 0.2.0`, provider `medgemma2: available` | `q8-integrate-install.log`, `q8-integrate-diagnose.log` |
| R1-Q8 (scalar reference over the Q8_0 file, 3 ids) | reference-captured (P2): token files byte-equal to 0.1.0's, sha256 equals the pin | kit `$K/out/medq8-r1-e1-20261213T062641Z`; `$W/medgemma-q8.gpu/r1/` |
| Q-X1 (R1-Q8 vs R1-BF16) | cpu-tested, information: mean KL 3.98e-02 / 3.33e-02 / 1.36e-01 | `hw-notes/results/q8-vs-bf16.txt` |
| Q-X2 (llama.cpp b11719 CPU vs R1-Q8) | cpu-tested, information: mean KL 6.93e-02 / 3.46e-02 / 9.21e-02 | kit `$K/out/medq8-llama-e1-20261213T065059Z`; `hw-notes/results/llama-vs-r1.txt` |
| Device payloads (gpu-1-serve-parity, gpu-2-speed, gpu-3-image-parity, g5-encoder, g5-reference, url-install, url-smoke) | written, `bash -n` clean, NOT run | `hw-notes/payloads/`, `$K/payloads/` (byte-equal) |
| Q-G3, Q-G4, Q-IMG, Q-S1, Q-G9, Q-G5 | not run | |

## Checks (P4)

- Banned constructs over the tree outside hw-notes: none in C++ or CMake (no execute_process, FetchContent, network or process launching; getenv only in tests/).
  The `tools/*.py` helpers and `http` strings in docs are unchanged from 0.1.0 and are not built targets.
- Scrub (compute-host, /home/, /mnt/, /tmp/, /var/tmp, storage host, journal, personal names) over the tree outside hw-notes and over the new commit messages: 0 hits.
- Every path in extension.json `licenses` exists; `docs/registry-entry-0.2.0.json` parses.
- Docs vs code: model ids, the Q8_0 id rule, the file types 32 and 7, the sidecar remedy text and test names agree.
- RECIPES.md: every repo path it names exists in the staged tree; every kit file exists; payload copies equal the branch.

## Older notes (P2)


Labels: written / compiled / cpu-tested / reference-captured / measured. Nothing here is "measured" on a device.

| Item | Label | Where |
|---|---|---|
| Public v0.1.0 (`afa004a`) staged to `$W/medgemma-q8-ref` | compiled (`medgemma_reference_probe` only, 37 s) | `$W/medgemma-q8-ref.build` |
| Model directory `MD` (`medq8-mkdir.sh`, run) | written, links resolve | `$W/medgemma-q8.gpu/model-q8` |
| `medq8-r1-e1` (R1-Q8) | reference-captured (3 ids; token files byte-equal to 0.1.0's; file sha256 equals the pin; about 2 min per prompt, 15.6 GB max RSS (mapped file)) | kit `$K/out/medq8-r1-e1-20261213T062641Z`; files `$W/medgemma-q8.gpu/r1/<id>.{i32,g4lg,trace}` |
| Q-X1 `q8-vs-bf16.txt` | cpu-tested (information), numbers in `hw-notes/results/q8-vs-bf16.txt` | `$W/medgemma-q8.gpu/r1/q8-vs-bf16.txt` |
| Q-X2 tool `llama_logits` | compiled against muse-q4-llama b11719 | `$W/medgemma-q8.gpu/llama/llama_logits` |
| Q-X2 run (`medq8-llama-e1`) | cpu-tested (information), `hw-notes/results/llama-vs-r1.txt` | kit `$K/out/medq8-llama-e1-20261213T065059Z`; `$W/medgemma-q8.gpu/r1/llama-vs-r1.txt` |
| Device payloads (gpu-1-serve-parity, gpu-2-speed, gpu-3-image-parity, g5-encoder, g5-reference, url-install, url-smoke) | written, `bash -n` clean, NOT run | `hw-notes/payloads/`, copies in `$K/payloads/` |

Notes: the R1-Q8 job's directory has an `overlap` file (another lane was busy): irrelevant for a reference. Base of this work: public v0.1.0
(`afa004a`); the reference code is the same in 0.2.0 (rerun `medq8-r1-e1` only if a merged 0.1.1 changes `reference.cpp` or what R1 depends on).
Sidecar link currently points at the Library copy (no local BF16 mmproj copy existed at 07:25). Payload copies in `$K/payloads/` equal this branch.
See RECIPES.md section 7 for deviations.
