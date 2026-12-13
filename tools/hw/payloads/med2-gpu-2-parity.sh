#!/usr/bin/env bash
# medgemma step 2 (G3 decode and G4 one-call prefill vs R1): per E1 id, medgemma_gpu_probe on R1's token file
# (decode: --chunk 1 with residual taps 0..29; prefill: one call), then the logit comparison against R1.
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
launch() { # name, then probe args
  local name=$1; shift
  echo "== $name start $(date -u +%T)" >> "$OUT/probes.log"
  "$TIME" -v -o "$OUT/time-$name.txt" "$P/medgemma_gpu_probe" --model "$BF16" "$@" >> "$OUT/probes.log" 2>&1
  local r=$?
  echo "== $name rc=$r end $(date -u +%T) gtt_after=$(cat $CARD/mem_info_gtt_used)" >> "$OUT/probes.log"
  [ $r = 0 ] || rc=1
  return $r
}
summarize() { # id mode (decode|prefill|rows8) candidate [trace taps]
  local id=$1 mode=$2 cand=$3; shift 3
  "$PY" -I "$EXT/tools/hw/compare_blocks.py" "$GW/r1/$id.g4lg" "$cand" "$@" > "$OUT/$id-$mode.json" 2> "$OUT/$id-$mode.err" || { echo "$id $mode compare failed" >> "$OUT/summary.txt"; rc=1; return; }
  "$PY" -I "$EXT/tools/compare_logits.py" "$GW/r1/$id.g4lg" "$cand" > "$OUT/$id-$mode.compare.txt" 2>&1 || true
  "$PY" -I - "$OUT/$id-$mode.json" "$id" "$mode" >> "$OUT/summary.txt" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
diffs = ["pos%d:r1=%d/gpu=%d(r1margin=%.3g)" % (x["position"], x["r1_top1"], x["gpu_top1"], x["r1_margin"])
         for x in d["top1_differences"]]
print("%s %s rows=%d mean_kl=%.3e max_kl=%.3e top1=%s nonfinite=%d top1_differences=[%s]" % (
    sys.argv[2], sys.argv[3], d["rows"], d["kl_mean"], d["kl_max"], d["top1_agreement"], d["nonfinite"], " ".join(diffs)))
PYEOF
}
for id in $IDS; do
  [ -s "$GW/r1/$id.i32" ] && [ -s "$GW/r1/$id.g4lg" ] || { echo "missing R1 for $id in $GW/r1" | tee -a "$OUT/probes.log"; rc=1; continue; }
  if [ "$id" = e1-long ]; then
    launch "$id-rows8" --tokens "$GW/r1/$id.i32" --chunk 8 --logits-out "$GW/gpu/$id-rows8.g4lg" \
      && summarize "$id" rows8 "$GW/gpu/$id-rows8.g4lg"
    continue
  fi
  launch "$id-decode" --tokens "$GW/r1/$id.i32" --chunk 1 --logits-out "$GW/gpu/$id-decode.g4lg" \
    --taps "$TAPS" --taps-out "$GW/gpu/$id.taps" \
    && summarize "$id" decode "$GW/gpu/$id-decode.g4lg" --trace "$GW/r1/$id.trace" --taps "$GW/gpu/$id.taps"
  launch "$id-prefill" --tokens "$GW/r1/$id.i32" --logits-out "$GW/gpu/$id-prefill.g4lg" \
    && summarize "$id" prefill "$GW/gpu/$id-prefill.g4lg"
done
( cd "$GW/gpu" && ls -l ) > "$OUT/gpu-files.txt" 2>&1
cat "$OUT/summary.txt" 2>/dev/null
exit $rc
