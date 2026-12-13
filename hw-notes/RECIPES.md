# RECIPES (hardware agent working file)

Working file: it names compute-host paths. It belongs under a top-level `hw-notes/` directory that the filer deletes
before tagging; it is never published.

All paths on compute-host are under `/var/tmp/extension-tests` (`W`). Kit: `K=$W/gpu-kit`. Payloads are staged in
`$K/payloads/` (`med2-*.sh`, written by med-ref-payloads); the same files, with `W`/`LIB` as required variables, are in the repo
on branch `hw` under `tools/hw/payloads/`. Check `$K/STOP` before any compute-host command that takes over a minute.

## 1. Staging (from the storage host worktree, no lane needed)

```sh
# storage host worktree /tmp/extension-work/wt/medgemma-gufo-extension (branch main, head recorded in STATUS.md)
rsync -a --delete --exclude .git /tmp/extension-work/wt/medgemma-gufo-extension/ \
  compute-host:/var/tmp/extension-tests/medgemma-gufo-extension/
git -C /tmp/extension-work/wt/medgemma-gufo-extension rev-parse HEAD   # write it to ...medgemma-gufo-extension.staged-head.txt on compute-host
```

Refresh the payloads from the `hw` branch only if they changed: the compute-host copies in `$K/payloads/` carry the compute-host paths.

## 2. Build (CPU and HIP targets, under the lock)

Follow `/tmp/extension-tests/exec/RECIPES.md` sections 3 and 4 with the names replaced
(`medgemma-gufo-extension`, build dir `...medgemma-gufo-extension.build`):

```sh
remote-exec compute-host --cwd /var/tmp/extension-tests -- \
  flock -w 3600 /var/tmp/extension-tests/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  cmake --build /var/tmp/extension-tests/medgemma-gufo-extension.build -j24
```

Probe binaries: `$W/medgemma-gufo-extension.build/extensions/build/medgemma/build/medgemma_{reference,gpu,vision,vision_generate}_probe`.
Check `df -h /nix` shows 40 GB free first.

## 3. Module install into an empty store (no lane needed)

`med2-gpu-1-load.sh` does this itself when `$W/medgemma-gufo-extension.modules-${MODN:-1}/store/medgemma` is absent. To do it ahead:

```sh
M=/var/tmp/extension-tests/medgemma-gufo-extension.modules-1
ssh compute-host "mkdir -p $M/home $M/store"
remote-exec compute-host --cwd /var/tmp/extension-tests -- \
  flock -w 3600 /var/tmp/extension-tests/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -- nice -n 10 \
  runtime-test -- \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=16 HOME=$M/home \
  GUFO_SDK_DIR=/var/tmp/extension-tests/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$M/store \
  /var/tmp/extension-tests/sdk/gufo-0.41.0/bin/gufo extension install /var/tmp/extension-tests/medgemma-gufo-extension --yes
```

A fresh store for a new head: use `MODN=2` (any new suffix) in the job's `env`.

## 4. Kit jobs (model directory `/opt/models/weights/gufoext-medgemma-2-26b-a4b-it-bf16-gguf`)

GPU jobs (the file maps 50.5 GB, so each launch reads over NFS, about 6 min cold). Exit 75 or 76: wait a few minutes, retry.

```sh
W=/var/tmp/extension-tests; K=$W/gpu-kit; R=/dev/dri/renderD128
G="remote-exec compute-host --cwd $W -- runtime-test --allow-gpu $R -- env WAIT=3600"
$G bash --noprofile --norc $K/gpu_job.sh med2-gpu-1-load  $K/payloads/med2-gpu-1-load.sh   1800 60
$G IDS="e1-genoa e1-mi-types" bash --noprofile --norc $K/gpu_job.sh med2-gpu-2-parity $K/payloads/med2-gpu-2-parity.sh 3600 60
$G bash --noprofile --norc $K/gpu_job.sh med2-gpu-3-serve $K/payloads/med2-gpu-3-serve.sh 1800 60
$G bash --noprofile --norc $K/gpu_job.sh med2-gpu-4-image-parity $K/payloads/med2-gpu-4-image-parity.sh 2400 60
```

(Put `IDS=...` or `MODN=...` inside the `env`: `env WAIT=3600 IDS="..." bash ...`.)

| Step | max seconds | need GiB | Evidence |
|---|---|---|---|
| `med2-gpu-1-load` | 1800 | 60 | load, one greedy prompt (a) |
| `med2-gpu-2-parity` (IDS `e1-genoa e1-mi-types`; the other three E1 ids and `e1-long` if budget remains) | 3600 | 60 | G3 decode, G4 prefill (a) |
| `med2-gpu-3-serve` | 1800 | 60 | text then image request, TTFT, tok/s, GTT, RSS (b, c) |
| `med2-gpu-4-image-parity` (optional) | 2400 | 60 | G5 at 1120 soft tokens |
| `med2-r1-e1` (CPU lane, done in the code round) | 5400 | 24 | R1 reference |

R1 is a CPU job: `runtime-test -- env LANE=cpu WAIT=3600 IDS="..." bash --noprofile --norc $K/gpu_job.sh med2-r1-e1 $K/payloads/med2-r1-e1.sh 5400 24`.
Rerun it for the remaining ids (`IDS="e1-chads e1-anion-gap e1-pubmed-style"`, `e1-long` alone) when the parity step is to cover them.

Prerequisites for step 2: R1 files in `$W/medgemma-gufo-extension.gpu/r1/<id>.{i32,g4lg,trace}`. Step 3 needs the module from step 1.
The sample image is `$W/medgemma-gufo-extension.gpu/img/cxr-pa.png` (CC0 chest X-ray, hash-checked, see STATUS.md).

Interpreting step 2: `summary.txt` in the kit output has one line per id and mode; limits are G3 mean KL <= 1e-4 with top-1 identical
apart from listed routing near-ties, G4 mean KL <= 1e-3 (frozen in `docs/models/medgemma-2-26b-a4b/EVAL.md`). `<id>-decode.json`
holds the per-layer residual comparison (R1 trace against the GPU taps) for tracing a top-1 difference.
Incidents (amdgpu reset, ring timeout): follow NIGHT-RULES (append to INCIDENTS.md, wait 5 minutes, retry once).
