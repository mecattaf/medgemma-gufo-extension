# RECIPES, medgemma-q8 (hardware agent working file)

Working file: it names compute-host paths and belongs under `hw-notes/`, which the filer deletes before tagging; it is never
published. Based on 0.1.0's `hw-notes/RECIPES.md` with the names replaced. Check `$K/STOP` before any compute-host command
over a minute. Kit jobs are launched in the background.

```sh
W=/var/tmp/extension-tests; K=$W/gpu-kit
MD=$W/medgemma-q8.gpu/model-q8
QSET=$W/weights-local/gufoext-medgemma-2-26b-a4b-it-q8-gguf     # complete when $QSET.COMPLETE exists
```

Payloads are in this branch under `hw-notes/payloads/` and copied to `$K/payloads/` (scp the whole `medq8-*` set; the
copies on compute-host are what the kit runs; re-copy when the branch changes). Every path in them comes from `W`, `SRC`,
`B`, `MD`, `MODN` with the defaults below.

## 1. Model directory (no lane; idempotent)

`hw-notes/payloads/medq8-mkdir.sh` (`ssh compute-host bash -s < medq8-mkdir.sh`) creates `$MD` with
`medgemma-2-26B-A4B-it-Q8_0.gguf -> $QSET/...` and `mmproj-medgemma-2-26B-A4B-it-BF16.gguf -> ` the local BF16 sidecar copy
if `$W/weights-local/gufoext-medgemma-2-26b-a4b-it-mmproj-bf16/<file>` exists, else the Library's. It also copies
`cxr-pa.png` (sha256 `a43431b0...2be1`) to `$W/medgemma-q8.gpu/img/`. Never pass `$QSET` itself as a model directory (its sidecar is
the unsupported Q8_0 one). Warm before a device job: `cat $MD/*.gguf > /dev/null` (background, outside the lane).

## 2. Staging and build (no lane)

Reference build (this package, v0.1.0 `afa004a`, only `medgemma_reference_probe`, the code is identical to 0.2.0's):
```sh
git -C <wt> archive afa004a | ...   # or rsync the clone: rsync -a --delete --exclude .git/ <wt>/ compute-host:$W/medgemma-q8-ref/
EXT=$W/medgemma-q8-ref; B=$W/medgemma-q8-ref.build
remote-exec compute-host --cwd $W -- flock -w 3600 $W/locks/build.lock systemd-run --user --scope -q \
  -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 nix develop $W/sdk/checked-profile --command \
  bash $W/sdk/bin/intree.sh configure $EXT $B
remote-exec ... same prefix ... nix develop $W/sdk/checked-profile --command env JOBS=24 \
  bash $W/sdk/bin/intree.sh build $EXT $B medgemma_reference_probe
```
(preflight: `df -h /nix` at least 40 GB free; `$K/STOP` absent). The release build of the hardware round is the same with
`EXT=$W/medgemma-q8` (the `q8` branch), `B=$W/medgemma-q8.build`, no target list (all manifest targets); probes are then in
`$B/extensions/build/medgemma/build/` (this is the `B` of the payloads, default `$SRC.build/extensions/build/medgemma/build`).

## 3. Module install into a fresh store (no lane)

```sh
M=$W/medgemma-q8.modules-1      # new suffix for a new head (MODN=2 ...)
ssh compute-host "mkdir -p $M/home $M/store"
remote-exec compute-host --cwd $W -- flock -w 3600 $W/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -- nice -n 10 \
  runtime-test -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=16 \
  HOME=$M/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$M/store \
  $W/sdk/gufo-0.41.0/bin/gufo extension install $W/medgemma-q8 --yes
```
`gufo diagnose --section extensions` with the same env must list `medgemma 0.2.0`.

## 4. Kit jobs

Device jobs: need 34 GiB (the first job; later measured peak + 2). Exit 75 or 76: relaunch after a few minutes.
CPU jobs: need 8 GiB (file mapped only). `# lane: cpu` payloads go to the CPU lane without `LANE=cpu`; the commands pass it anyway.

```sh
G="remote-exec compute-host --cwd $W -- runtime-test --allow-gpu /dev/dri/renderD128 -- env WAIT=3600"
C="remote-exec compute-host --cwd $W -- runtime-test -- env LANE=cpu WAIT=3600"
$C bash --noprofile --norc $K/gpu_job.sh medq8-r1-e1       $K/payloads/medq8-r1-e1.sh        3600 8     # done (STATUS.md)
$C bash --noprofile --norc $K/gpu_job.sh medq8-llama-e1    $K/payloads/medq8-llama-e1.sh     3600 8     # Q-X2 information
$G bash --noprofile --norc $K/gpu_job.sh medq8-gpu-1-serve-parity $K/payloads/medq8-gpu-1-serve-parity.sh 2400 34
$G bash --noprofile --norc $K/gpu_job.sh medq8-gpu-2-speed $K/payloads/medq8-gpu-2-speed.sh   900 34      # need = measured peak + 2
$C bash --noprofile --norc $K/gpu_job.sh medq8-g5-encoder  $K/payloads/medq8-g5-encoder.sh  2400 8      # optional, before gpu-3 (3 GiB real)
$G bash --noprofile --norc $K/gpu_job.sh medq8-gpu-3-image-parity $K/payloads/medq8-gpu-3-image-parity.sh 2400 34   # optional
$C bash --noprofile --norc $K/gpu_job.sh medq8-g5-reference $K/payloads/medq8-g5-reference.sh 3600 8     # optional, after gpu-3
```
Put `IDS=...`, `MODN=...`, `SRC=...`, `B=...` inside the `env` (`env WAIT=3600 MODN=2 IDS="e1-genoa e1-chads" bash ...`).

| Step | max s | need GiB | Lane | Evidence |
|---|---|---|---|---|
| `medq8-r1-e1` | 3600 | 8 | cpu | R1-Q8 (`$W/medgemma-q8.gpu/r1/<id>.{i32,g4lg,trace}`) |
| `medq8-llama-e1` | 3600 | 8 | cpu | Q-X2 (information) |
| `medq8-gpu-1-serve-parity` | 2400 | 34 | device | Q-G3, Q-G4, Q-IMG, Q-S1, Q-G9, tripwires |
| `medq8-gpu-2-speed` | 900 | 34 (peak + 2) | device | Q-S1 rerun alone, host facts, probe decode rate |
| `medq8-g5-encoder` | 2400 | 8 | cpu | reference vision rows (`img/g5/ref.g4ve`) |
| `medq8-gpu-3-image-parity` | 2400 | 34 | device | Q-G5 GPU part |
| `medq8-g5-reference` | 3600 | 8 | cpu | Q-G5 comparison |
| `medq8-url-smoke` | 900 | 34 | device | evidence d (name contains `url-smoke`) |

Step 1 reads `serve/serve.models.json` (expected id `medgemma-2-26B-A4B-it-Q8_0`; no `--served-model-name` is passed),
`serve/serve.speed.json` (three runs per case plus medians; Q-S1 reads `text.median_decode_tok_per_s`, limit 36.0),
`parity/summary.txt` (one line per id and mode against R1-Q8), `ops/*.log`. A job directory containing `overlap` is not clean for speed.
`serve/env.txt` holds `load_to_ready_seconds`, `gtt_after_load`, `server_peak_rss_kib`; `serve/gtt_peak.txt` the sampled GTT peak.

## 5. URL smoke (after the tag)

```sh
REV=<commit the v0.2.0 tag points to> bash $K/payloads/medq8-url-install.sh      # CPU/compile, under the build lock, no lane
$G bash --noprofile --norc $K/gpu_job.sh medq8-url-smoke $K/payloads/medq8-url-smoke.sh 900 34
```

## 6. Q-X2 tool (information, never in the manifest)

Compile against the existing llama.cpp b11719 CPU build (not rebuilt, not written) inside `nix develop $W/sdk/checked-profile`:
```sh
L=$W/muse-q4-llama
c++ -std=c++17 -O2 -Wall -o $W/medgemma-q8.gpu/llama/llama_logits <wt>/tools/llama_logits.cpp \
  -DGUFO_LLAMA_BACKEND_DIR="\"$L/build/bin\"" -I$L/src/include -I$L/src/ggml/include \
  -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
```
`hw-notes/payloads/llama-build.sh` is the script that did it (under the build lock, MemoryMax=8G).

## 7. Deviations from the plan

- `medgemma_gpu_probe` comparisons use `tools/hw/compare_blocks.py` (same read(), same formulas as `compare_logits.py`, in blocks so it
  runs under 16 GiB); the Q-X1 and Q-X2 numbers use `tools/compare_logits.py` itself.
- Step 1 runs the four tripwire tests last (as 0.1.0 did), not first: a kernel fault there cannot cost the serve and parity evidence.
- `serve_smoke.py` is not in the v0.1.0 tree (it lives on 0.1.0's `hw` branch): `payloads/medq8-serve_smoke.py` is a copy, the payloads
  take it from the payload directory.
- `medq8-g5-encoder.sh` is an extra CPU step (the med2 pattern needs the reference encoder rows before the GPU image step).
- Speed repeats use the same prompt three times; with the continuation cache off the engine may still reuse a prefix inside one
  server: ttft and prefill rate are therefore given per run and the first run is named; decode tok/s is unaffected.
