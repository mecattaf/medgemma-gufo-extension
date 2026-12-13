#!/usr/bin/env bash
# medgemma step 2 (G3 decode and G4 one-call prefill vs R1): ONE medgemma_gpu_probe launch (--batch, so the
# 47 GiB upload happens once) runs, per E1 id, R1's token file as decode (--chunk 1, residual taps 0..29) and as
# one-call prefill, each on a fresh session; then the logit comparison against R1.
# One summary line per prompt and mode in summary.txt (mean KL, max KL, top-1 differences).
# $1 = kit output dir. Env: IDS (default "e1-genoa e1-mi-types"; "e1-long" only when named, rows of 8).
# Needs R1 from med2-r1-e1 for the same ids. Runs inside the kit (runtime-test --allow-gpu).
set -uo pipefail
OUT=${1:?kit output dir}; KITOUT=$OUT
W=${W:?set W to the work root that holds the staged source, build, sdk and venv}
EXT=$W/medgemma-gufo-extension
P=$W/medgemma-gufo-extension.build/extensions/build/medgemma/build
GW=$W/medgemma-gufo-extension.gpu
LIB=${LIB:?set LIB to the model directory (BF16 GGUF plus its mmproj sidecar)}
BF16=$LIB/medgemma-2-26B-A4B-it-BF16.gguf
PY=$W/venv/python/bin/python3
TIME=${TIME:-/usr/bin/time}
CARD=/sys/class/drm/card1/device
TAPS=$(seq -s, 0 29)
IDS=${IDS:-e1-genoa e1-mi-types}
mkdir -p "$GW/gpu"
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r) ids=$IDS"
  echo "gufo $($W/sdk/gufo-0.41.0/bin/gufo --version 2>&1)"
  ls -l "$P/medgemma_gpu_probe"
  echo "probe $(sha256sum "$P/medgemma_gpu_probe")"
  stat -L -c '%n %s %y' "$BF16"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "gtt_used=$(cat $CARD/mem_info_gtt_used) vram_used=$(cat $CARD/mem_info_vram_used)"
  grep -E 'MemAvailable|^Cached' /proc/meminfo
} > "$OUT/env.txt" 2>&1
rc=0
SPEC=$OUT/batch.spec; : > "$SPEC"; RUNS=""
for id in $IDS; do
  [ -s "$GW/r1/$id.i32" ] && [ -s "$GW/r1/$id.g4lg" ] || { echo "missing R1 for $id in $GW/r1" | tee -a "$OUT/probes.log"; rc=1; continue; }
  if [ "$id" = e1-long ]; then
    echo "$GW/r1/$id.i32 8 $GW/gpu/$id-rows8.g4lg" >> "$SPEC"; RUNS="$RUNS $id:rows8"
    continue
  fi
  echo "$GW/r1/$id.i32 1 $GW/gpu/$id-decode.g4lg $GW/gpu/$id.taps" >> "$SPEC"
  echo "$GW/r1/$id.i32 0 $GW/gpu/$id-prefill.g4lg" >> "$SPEC"
  RUNS="$RUNS $id:decode $id:prefill"
done
[ -s "$SPEC" ] || { echo "nothing to run" >&2; exit 1; }
( while sleep 1; do echo "$(date +%s) $(cat $CARD/mem_info_gtt_used)"; done > "$OUT/gtt.tsv" ) & SAMP=$!
echo "== batch start $(date -u +%T)" >> "$OUT/probes.log"
"$TIME" -v -o "$OUT/time-batch.txt" "$P/medgemma_gpu_probe" --model "$BF16" --batch "$SPEC" --taps "$TAPS" >> "$OUT/probes.log" 2>&1
r=$?
echo "== batch rc=$r end $(date -u +%T) gtt_after=$(cat $CARD/mem_info_gtt_used)" >> "$OUT/probes.log"
kill $SAMP 2>/dev/null
sort -k2 -n "$OUT/gtt.tsv" | tail -1 > "$OUT/gtt_peak.txt"
[ $r = 0 ] || rc=1
summarize() { # id mode (decode|prefill|rows8) candidate [trace taps]
  local id=$1 mode=$2 cand=$3; shift 3
  "$PY" -I "$EXT/tools/hw/compare_blocks.py" "$GW/r1/$id.g4lg" "$cand" "$@" > "$OUT/$id-$mode.json" 2> "$OUT/$id-$mode.err" || { echo "$id $mode compare failed" >> "$OUT/summary.txt"; rc=1; return; }
  "$PY" -I - "$OUT/$id-$mode.json" "$id" "$mode" >> "$OUT/summary.txt" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
diffs = ["pos%d:r1=%d/gpu=%d(r1margin=%.3g)" % (x["position"], x["r1_top1"], x["gpu_top1"], x["r1_margin"])
         for x in d["top1_differences"]]
print("%s %s rows=%d mean_kl=%.3e max_kl=%.3e top1=%s nonfinite=%d top1_differences=[%s]" % (
    sys.argv[2], sys.argv[3], d["rows"], d["kl_mean"], d["kl_max"], d["top1_agreement"], d["nonfinite"], " ".join(diffs)))
PYEOF
}
for run in $RUNS; do
  id=${run%%:*}; mode=${run#*:}
  case $mode in
    decode) [ -s "$GW/gpu/$id-decode.g4lg" ] && summarize "$id" decode "$GW/gpu/$id-decode.g4lg" --trace "$GW/r1/$id.trace" --taps "$GW/gpu/$id.taps" ;;
    *) [ -s "$GW/gpu/$id-$mode.g4lg" ] && summarize "$id" "$mode" "$GW/gpu/$id-$mode.g4lg" ;;
  esac
done
( cd "$GW/gpu" && ls -l ) > "$OUT/gpu-files.txt" 2>&1
cat "$OUT/summary.txt" 2>/dev/null
exit $rc
