# STATUS (hardware agent working file)

Working file: it names compute-host paths. It belongs under a top-level `hw-notes/` directory that the filer deletes
before tagging; it is never published. Labels: written / compiled / cpu-tested / reference-captured / not run.

Payloads were written against `304ba18`; `main` now merges them (`hw` merged, docs and notices added). Payload copies: branch `hw`,
`tools/hw/payloads/` (head recorded in the results file). Compute host paths: staged payloads `gpu-kit/payloads/med2-*.sh`,
run files `/var/tmp/extension-tests/medgemma-gufo-extension.gpu/{r1,gpu,img,serve}`.

| Item | written | compiled | cpu-tested | reference-captured | Kit output directory |
|---|---|---|---|---|---|
| `med2-r1-e1.sh` | yes | n/a | `bash -n` ok; started and ran as a kit CPU job | see section R1 below | see R1 below |
| `med2-gpu-1-load.sh` | yes | n/a | `bash -n` ok | n/a | not run |
| `med2-gpu-2-parity.sh` | yes | n/a | `bash -n` ok | n/a | not run |
| `med2-gpu-3-serve.sh` | yes | n/a | `bash -n` ok; the embedded Python only parsed by `bash -n` as a heredoc | n/a | not run |
| `med2-gpu-4-image-parity.sh` | yes | n/a | `bash -n` ok | n/a | not run |
| probes `medgemma_{reference,gpu,vision,vision_generate}_probe` | yes (engine) | yes (med-engine, HIP gfx1151) | 13/13 CPU ctest | n/a | n/a |
| sample image | n/a | n/a | n/a | fetched | `.gpu/img/cxr-pa.png` |

Nothing in this file ran on the GPU. Untested payload details to watch when they first run: the module install inside
`med2-gpu-1-load.sh` (needs the SDK route and a build under the kit; pre-install per RECIPES.md section 3 to avoid that), the
`--tokens 1120` option of `medgemma_vision_probe --prepare`, and `gufo serve llm` readiness via `/v1/models`.

## Sample image

On the storage host one plain HTTPS GET of the URL in `prompts.json` gave 4,198,015 bytes with sha256
`a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1` (both match). Copied to
`.gpu/img/cxr-pa.png` on compute-host (hash re-checked there). Not added to the repo. Fallback `cup-512.png` not needed.

## R1 (reference capture)

Probe: `medgemma_reference_probe --half-kv` (scalar CPU, FP32 activations) over the BF16 GGUF, run as a kit CPU job
(`LANE=cpu`, max 5400 s, need 24 GiB). Kit output directory (compute-host):

- Job A, ids `e1-genoa e1-mi-types`: `/var/tmp/extension-tests/gpu-kit/out/med2-r1-e1-20261213T001118Z` (status rc 0, ended 01:32Z; `overlap` present: the GPU lane was busy at some point,
  which does not affect R1). **reference-captured** for both.
  - `e1-genoa`: 22 tokens (88 B), 4080 s (cold NFS: the storage host disk was saturated, 1-8 MB/s).
  - `e1-mi-types`: 33 tokens (132 B), 251 s (file in the compute-host page cache).
  - Files in `/var/tmp/extension-tests/medgemma-gufo-extension.gpu/r1/`: `<id>.i32`, `<id>.g4lg`, `<id>.trace` for both ids.
    sha256 of the token files: `e1-genoa.i32` 7ddd561c2bb806332ec51ae4bb58fdbac226fee43bcfbf888dd59515c7d23193,
    `e1-mi-types.i32` aae19111b591bc3878eba8bebb34a9116873720174858142ac3ae5c66f31d6b1.
  - BF16 sha256 the run read (`bf16.sha256` in the kit directory): `e20d7cb85f94c773193719512fd0618dd260b81ff84cbec2075497ea2efb1eb5`
    (equals the pinned hash).
- Job B, ids `e1-chads e1-anion-gap e1-pubmed-style`: `/var/tmp/extension-tests/gpu-kit/out/med2-r1-e1-20261213T013232Z`. **Not complete when this file was written** (started 01:40Z; the host
  load average was about 45 from other units' builds, so the 24-thread probe ran slowly; `e1-chads` had run 32 minutes). Check
  `/var/tmp/extension-tests/gpu-kit/out/med2-r1-e1-20261213T013232Z/r1.log` and `status.json`; the files `<id>.{i32,g4lg,trace}` appear in `.gpu/r1/` as each id finishes. If the kit killed it
  at its 5400 s limit, rerun with `IDS="<missing ids>"`; the compute-host page cache keeps the model file, so a rerun is quick unless the cache was evicted.
- Not captured: `e1-long` (not requested tonight; `IDS=e1-long` runs it from `tools/hw/e1-long.i32`).
- A cold read of the 50.5 GB file is the dominant cost when the storage host disk is busy: warm the cache with one sequential
  `dd if=<file> of=/dev/null bs=16M` on compute-host before a GPU launch (done once tonight; it reached 51 GB in 3320 s at about 15 MB/s).

## Integration (med-integrate, 2026-12-13)

- Source head built, tested and installed: `3e02d015cab834e2c59f3ee7e1d2afe5537ae829` (main). The commit that records this
  section follows it and changes only `hw-notes/STATUS.md`; the head on origin/main is in the results file
  `/tmp/extension-work/results/medgemma-code-med-integrate.md` and in `git ls-remote`.
- Staged at `/var/tmp/extension-tests/medgemma-gufo-extension` (identical to that head minus `.git`), build dir `.build`.
- Build: all 30 manifest targets, `-j24`, MemoryMax=32G under build.lock, rc 0, no "skipping" lines
  (`/var/tmp/extension-tests/medgemma-gufo-extension.logs/build-<stamp>.log`, newest).
- CPU ctest (`-R '^medgemma\.'`, ref.lock, MemoryMax=16G, runtime-test, GPU hidden, `GUFO_MEDGEMMA_MODEL` = Library BF16 file):
  13/13 passed, 0 failed, including `medgemma.artifact` and `medgemma.model_dir`
  (`.logs/ctest-cpu-<stamp>.log`, newest).
- Module install (CPU side, no model load): `gufo extension install` into an empty store succeeded;
  `gufo diagnose --section extensions` lists `medgemma 0.1.0` and `provider medgemma2: available`
  (`.logs/install-check.log`).
- **Modules directory for `med2-gpu-1-load.sh`**: `/var/tmp/extension-tests/medgemma-gufo-extension.modules-1797128592`
  (store under `store/`, HOME under `home/`). `medgemma-gufo-extension.modules-1` is a symlink to it, so the payload's default
  `MODN=1` finds `store/medgemma` and skips the install; or pass `MODN=1797128592`.
- Banned-construct check over the tree: no network or process launching, no `execute_process`/`FetchContent`, `getenv` only in
  tests, no prebuilt binaries, only `<gufo/ext/...>` headers, no key or id owned by gemma4. Nothing to fix.
- Scrub: the tree (outside `hw-notes/`) and every commit message are clean. The two "Strix Halo" donor strings were reworded
  (VENDORED.md section 8).
- R1 prompts available for the GPU parity step: `e1-genoa` and `e1-mi-types` (files in `.gpu/r1/`). `e1-chads.i32` exists but its
  `.g4lg` and `.trace` are not there yet (job B unfinished when checked): parity on `e1-chads` is not possible until they appear.

## Hardware run (hardware agent, 2026-12-13 from 03:25 CET)

- Weights warm (03:27-03:44): `cat` of both GGUFs, 993 s, but only 7.5 GB of the 47 GB stayed in the page cache
  (cache pressure from other units). Every launch reads the file over NFS again: 536 s for the first parity load.
- R1 job B (`gpu-kit/out/med2-r1-e1-20261213T013232Z`): `e1-chads` finished at 02:43Z (33 tokens, 3788 s, thrashing
  on NFS). Stopped by this agent at 02:43Z during `e1-anion-gap` (it could not finish before its 5400 s limit and
  competed for the storage host disk). R1 present: `e1-genoa`, `e1-mi-types`, `e1-chads`. Not captured: `e1-anion-gap`,
  `e1-pubmed-style`, `e1-long`.
- `med2-gpu-1-load` (`...-20261213T023131Z`): withdrawn before it was admitted; the serve step covers the load and
  the directory route with the same single load.
- Parity run 1, `gpu-kit/out/med2-gpu-2-parity-20261213T024544Z` (head 15d2a17 probe, engine 3e02d01): rc 0, load
  535.7 s, peak GTT 52,549,361,664 B, probe RSS 739,392 KiB. G3 decode: e1-genoa mean KL 1.717e-05 (max 1.836e-04)
  22/22; e1-mi-types 3.586e-07 (3.936e-06) 33/33; e1-chads 3.636e-07 (2.502e-06) 33/33. G4 prefill: logits rows past
  the first were zeros: the BF16 tied vocabulary head was never computed for more than one row (batched GEMMs skip
  BF16). Fixed in b35218e (`Executor::Project`: one BF16 GEMV per row). Decode (one row) is unchanged by the fix.
- Rebuilt at b35218e (all targets, build.lock), CPU encoder for G5 run off-lane (`.gpu/img/g5/ref.g4ve`, 14:41 wall,
  RSS 2.6 GB, ref.lock). Fresh module store `medgemma-gufo-extension.modules-1797132065` installed from b35218e
  (digest e9eae333...), `diagnose` lists provider medgemma2 available; `modules-1` now points to it.
- Device queue: the supervisor reordered the queue (by family device time since 04:45); the combined job
  `med2-gpu-5-serve-parity` (serve, then parity at b35218e) was relaunched at 03:44:18Z.
- `med2-gpu-5-serve-parity-20261213T034418Z` (admitted 03:54:49Z, ended 04:16:41Z, rc 0, overlap present, module store
  `modules-1797132065` from b35218e): serve ready 490.1 s, text and image requests 200/stop, peak GTT 56,407,388,160 B,
  server VmHWM 1,525,360 KiB, TTFT 0.144 s / 1.605 s, decode 28.1 / 27.5 tok/s; parity load 448 s, G3 pass x3, G4
  pass e1-genoa 1.914e-05 and e1-mi-types 7.353e-05, FAIL e1-chads 1.062e-02 (rows 23/24 KL 0.060/0.285); GPU ops
  tests attention/kernel/moe/projection all PASS. CPU ctest at b35218e: 13/13 CPU tests pass
  (`.logs/ctest-cpu-20261213T*` newest; the 9 GPU-labelled tests skip or fail there because no device is visible).
- Queued next: `med2-gpu-6-g5-prefill-diag` (G5 device part, e1-chads prefill taps and chunked prefill, `gufo prompt`).
  Afterwards: CPU-lane `med2-g5-reference.sh` (G5 reference with --image-embd) and the off-device per-layer analysis.
- `med2-gpu-6-g5-prefill-diag-20261213T041725Z`: withdrawn at 04:41Z before admission. Minimum evidence was met; med2
  had the most device time of all families (used.med2 1844 s), so it was last in the device order and the wait would
  have held the filing. Ready to run later as is (G5 device part, e1-chads prefill taps + 16/8-row prefill, gufo
  prompt route); G5 then needs `med2-g5-reference.sh` on the CPU lane, and the per-layer analysis is
  `.gpu/layerdiag.py <r1 trace> <gpu prefill taps> <out.json>` (decode baseline in `.gpu/gpu/e1-chads-decode-layers.json`).
  The G5 encoder reference rows already exist: `.gpu/img/g5/ref.g4ve` (+ `cxr.rgb`, `prepare.txt` = 1776x1440).
