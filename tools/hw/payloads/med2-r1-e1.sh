#!/usr/bin/env bash
# medgemma R1: the scalar CPU reference (FP32 activations, binary16 KV) over the BF16 GGUF for the E1
# prompts, nothing on the GPU. Also writes the per-layer residual trace (--trace-out) so a G3 top-1
# difference can be traced without a rerun. A heavy CPU job (maps the 50.5 GB file): run it as a kit CPU job.
# $1 = kit output dir. IDS selects prompts (default: the five chat prompts; name e1-long to include it).
set -uo pipefail
OUT=${1:?kit output dir}; KITOUT=$OUT
W=${W:?set W to the work root that holds the staged source, build, sdk and venv}
REPO=$W/medgemma-gufo-extension
P=$W/medgemma-gufo-extension.build/extensions/build/medgemma/build
GW=$W/medgemma-gufo-extension.gpu
LIB=${LIB:?set LIB to the model directory (BF16 GGUF plus its mmproj sidecar)}
BF16=$LIB/medgemma-2-26B-A4B-it-BF16.gguf
PROMPTS=$REPO/docs/models/medgemma-2-26b-a4b/eval/prompts.json
PY=$W/venv/python/bin/python3
TIME=${TIME:-/usr/bin/time}
IDS=${IDS:-e1-genoa e1-mi-types e1-chads e1-anion-gap e1-pubmed-style}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-24} HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
mkdir -p "$GW/r1"
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r) omp=$OMP_NUM_THREADS ids=$IDS"
  echo "probe $(sha256sum "$P/medgemma_reference_probe")"
  stat -L -c '%n %s %y' "$BF16"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  grep -E 'MemAvailable|^Cached' /proc/meminfo
} > "$OUT/env.txt" 2>&1
rc=0
run() { # id, then probe args
  local id=$1; shift
  echo "== $id start $(date -u +%T)" >> "$OUT/r1.log"
  "$TIME" -v -o "$OUT/time-$id.txt" nice -n 10 "$P/medgemma_reference_probe" --model "$BF16" --half-kv \
    "$@" --tokens-out "$GW/r1/$id.i32" --logits-out "$GW/r1/$id.g4lg" --trace-out "$GW/r1/$id.trace" \
    >> "$OUT/r1.log" 2>&1
  local r=$?
  echo "== $id rc=$r end $(date -u +%T)" >> "$OUT/r1.log"
  [ $r = 0 ] || rc=1
}
for id in $IDS; do
  if [ "$id" = e1-long ]; then
    run "$id" --tokens-in "$REPO/tools/hw/e1-long.i32"
    continue
  fi
  msg=$("$PY" -I -c 'import json,sys
d=json.load(open(sys.argv[1]))
for c in d["E1_text_parity"]:
    if c["id"]==sys.argv[2] and "user" in c:
        sys.stdout.write(c["user"]); break
else:
    sys.exit(3)' "$PROMPTS" "$id") || { echo "no prompt for $id" >> "$OUT/r1.log"; rc=1; continue; }
  run "$id" --chat "$msg"
done
( cd "$GW/r1" && ls -l && sha256sum *.i32 ) > "$OUT/r1-files.txt" 2>&1
# The file is in the page cache now: record the hash this run read.
"$TIME" -v -o "$OUT/time-sha256.txt" sha256sum "$BF16" > "$OUT/bf16.sha256" 2>&1
grep -E 'MemAvailable|^Cached' /proc/meminfo > "$OUT/meminfo-after.txt"
exit $rc
