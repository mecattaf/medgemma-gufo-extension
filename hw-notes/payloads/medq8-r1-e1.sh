#!/usr/bin/env bash
# lane: cpu
# medgemma-q8 R1-Q8: the scalar CPU reference (FP32 activations, binary16 KV, exact Q8_0 dequantization) over the
# Q8_0 GGUF for the E1 prompts; nothing on the GPU. Also writes the per-layer residual trace. The file is only
# mapped read-only (need 8 GiB). Writes $W/medgemma-q8.gpu/r1/<id>.{i32,g4lg,trace}; each .i32 must be
# byte-equal to 0.1.0's token file (a difference stops the run: finding).
# $1 = kit output dir. IDS selects prompts (default the three E1 ids). SRC = staged tree (docs only), P = probe dir.
set -uo pipefail
OUT=${1:?out dir}
W=${W:-/var/tmp/extension-tests}
SRC=${SRC:-$W/medgemma-q8-ref}
P=${P:-$W/medgemma-q8-ref.build/extensions/build/medgemma/build}
GW=$W/medgemma-q8.gpu
OLD=$W/medgemma-gufo-extension.gpu/r1
MD=${MD:-$GW/model-q8}
Q8=$MD/medgemma-2-26B-A4B-it-Q8_0.gguf
PIN=277c033e71556639ad7bdb1d46af070a8b4c3b68bb2c0c130801b712b251b213
PROMPTS=$SRC/docs/models/medgemma-2-26b-a4b/eval/prompts.json
PY=$W/venv/python/bin/python3
TIME=/run/current-system/sw/bin/time
IDS=${IDS:-e1-genoa e1-mi-types e1-chads}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-24} HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
mkdir -p "$GW/r1"
[ -e "$Q8" ] || { echo "no model file $Q8 (run medq8-mkdir.sh)" >&2; exit 1; }
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r) omp=$OMP_NUM_THREADS ids=$IDS"
  echo "probe $(sha256sum "$P/medgemma_reference_probe")"
  stat -L -c '%n %s %y' "$Q8"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  grep -E 'MemAvailable|^Cached' /proc/meminfo
} > "$OUT/env.txt" 2>&1
rc=0
run() { # id, then probe args
  local id=$1; shift
  echo "== $id start $(date -u +%T)" >> "$OUT/r1.log"
  "$TIME" -v -o "$OUT/time-$id.txt" nice -n 10 "$P/medgemma_reference_probe" --model "$Q8" --half-kv \
    "$@" --tokens-out "$GW/r1/$id.i32" --logits-out "$GW/r1/$id.g4lg" --trace-out "$GW/r1/$id.trace" \
    >> "$OUT/r1.log" 2>&1
  local r=$?
  echo "== $id rc=$r end $(date -u +%T)" >> "$OUT/r1.log"
  [ $r = 0 ] || { rc=1; return 1; }
  if cmp -s "$GW/r1/$id.i32" "$OLD/$id.i32"; then
    echo "$id tokens equal to 0.1.0's token file" >> "$OUT/tokens-vs-0.1.0.txt"
  else
    echo "$id TOKENS DIFFER from 0.1.0's token file: finding, stop" >> "$OUT/tokens-vs-0.1.0.txt"
    rc=2; return 2
  fi
}
for id in $IDS; do
  msg=$("$PY" -I -c 'import json,sys
d=json.load(open(sys.argv[1]))
for c in d["E1_text_parity"]:
    if c["id"]==sys.argv[2] and "user" in c:
        sys.stdout.write(c["user"]); break
else:
    sys.exit(3)' "$PROMPTS" "$id") || { echo "no prompt for $id" >> "$OUT/r1.log"; rc=1; continue; }
  run "$id" --chat "$msg"
  [ $? = 2 ] && break
done
( cd "$GW/r1" && ls -l && sha256sum *.i32 ) > "$OUT/r1-files.txt" 2>&1
# The file is in the page cache now: record the hash this run read, once, and compare with the pin.
"$TIME" -v -o "$OUT/time-sha256.txt" sha256sum "$Q8" > "$OUT/q8.sha256" 2>&1
if [ "$(cut -d' ' -f1 "$OUT/q8.sha256")" = "$PIN" ]; then echo "sha256 equals pin $PIN" > "$OUT/q8.sha256.verdict"
else echo "sha256 DIFFERS from pin $PIN" > "$OUT/q8.sha256.verdict"; rc=1; fi
grep -E 'MemAvailable|^Cached' /proc/meminfo > "$OUT/meminfo-after.txt"
exit $rc
