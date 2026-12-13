#!/usr/bin/env bash
# medgemma-q8 step 1, one device job (Q8_0 text file + BF16 sidecar in the model directory MD):
#   serve  -> <out>/serve : `gufo serve llm --model $MD -c 131072` WITHOUT --served-model-name (the id /v1/models
#             shows is the id the engine reports: serve.models.json, expected medgemma-2-26B-A4B-it-Q8_0), then
#             s01-chat, s09-image-1120 (cxr-pa.png), then the speed requests three times each (serve.speed.json:
#             all runs, medians, ttft, prefill rate), GTT after load and sampled peak, server VmHWM, load to ready.
#   parity -> <out>/parity: medgemma_gpu_probe --batch over IDS (decode --chunk 1 and one-call prefill), then the
#             blockwise logit comparison against R1-Q8 (summary.txt: one line per id and mode).
#   ops    -> <out>/ops: the four kernel tripwire tests (no model). Run last: a kernel fault there cannot cost the
#             serve and parity evidence (0.1.0 did the same).
# $1 = kit output dir. Env: W, SRC (staged tree), B (build dir with the probes), MD, MODN (module store n), IDS, IMG,
# READY_S. Needs R1-Q8 (medq8-r1-e1) and the module installed in $W/medgemma-q8.modules-$MODN/store (RECIPES 3).
# Device job: run inside the kit (runtime-test --allow-gpu); need 34 GiB.
set -uo pipefail
OUT=${1:?kit output dir}
W=${W:-/var/tmp/extension-tests}
SRC=${SRC:-$W/medgemma-q8}
B=${B:-$SRC.build/extensions/build/medgemma/build}
GW=$W/medgemma-q8.gpu
MD=${MD:-$GW/model-q8}
MODN=${MODN:-1}
M=$W/medgemma-q8.modules-$MODN
GUFO=$W/sdk/gufo-0.41.0/bin/gufo
IMG=${IMG:-$GW/img/cxr-pa.png}
IDS=${IDS:-e1-genoa e1-mi-types e1-chads}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=$W/venv/python/bin/python3
CURL=/run/current-system/sw/bin/curl
TIME=/run/current-system/sw/bin/time
CARD=/sys/class/drm/card1/device
GTT=$CARD/mem_info_gtt_used
Q8=$MD/medgemma-2-26B-A4B-it-Q8_0.gguf
TAPS=$(seq -s, 0 29)
mkdir -p "$OUT/serve" "$OUT/parity" "$OUT/ops" "$GW/gpu"
[ -d "$M/store/medgemma" ] || { echo "module not installed in $M/store (RECIPES section 3)" >&2; exit 1; }
[ -s "$IMG" ] || { echo "no sample image $IMG" >&2; exit 1; }
[ -s "$HERE/medq8-serve_smoke.py" ] || { echo "no $HERE/medq8-serve_smoke.py" >&2; exit 1; }
SMOKE=$OUT/serve/tools; mkdir -p "$SMOKE"; cp "$HERE/medq8-serve_smoke.py" "$SMOKE/serve_smoke.py"
PROMPTS=$SRC/docs/models/medgemma-2-26b-a4b/eval/prompts.json
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r) ids=$IDS modn=$MODN"
  echo "gufo $($GUFO --version 2>&1)"
  echo "staged_head $(cat "$SRC.staged-head.txt" 2>&1)"
  ls -lL "$MD"
  stat -L -c '%n %s %y' "$Q8" "$MD/mmproj-medgemma-2-26B-A4B-it-BF16.gguf"
  echo "gpu_probe $(sha256sum "$B/medgemma_gpu_probe")"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "gtt_used=$(cat $GTT) vram_used=$(cat $CARD/mem_info_vram_used)"
  grep -E 'MemAvailable|^Cached' /proc/meminfo
} > "$OUT/env.txt" 2>&1
rc=0

# ---- serve -------------------------------------------------------------------------------------------------
S=$OUT/serve
PORT=$("$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
URL=http://127.0.0.1:$PORT
( export HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store
  cd "$S" || exit 1
  { echo "port=$PORT"; cat "$M/store/installed.json" 2>&1; echo "image $(stat -L -c '%n %s' "$IMG") $(sha256sum "$IMG" | cut -d' ' -f1)"; } > env.txt
  ( while sleep 1; do echo "$(date +%s) $(cat $GTT)"; done > gtt.tsv ) & SAMP=$!
  t0=$(date +%s.%N)
  "$GUFO" serve llm --model "$MD" -c 131072 --cache-ram-bytes off --host 127.0.0.1 --port "$PORT" > serve.log 2>&1 &
  SP=$!
  trap 'kill $SP 2>/dev/null; kill $SAMP 2>/dev/null' EXIT
  ( while kill -0 $SP 2>/dev/null; do
      awk '/^VmHWM:/{print $2}' /proc/$SP/status 2>/dev/null > rss_hwm_kib.txt.tmp && mv rss_hwm_kib.txt.tmp rss_hwm_kib.txt
      sleep 2; done ) & RSSP=$!
  ready=0
  ready_by=$(( $(date +%s) + ${READY_S:-2700} ))
  while [ "$(date +%s)" -lt "$ready_by" ]; do
    if "$CURL" -fsS --max-time 2 "$URL/v1/models" > serve.models.json 2>/dev/null; then ready=1; break; fi
    kill -0 $SP 2>/dev/null || break
    sleep 0.5
  done
  echo "ready=$ready load_to_ready_seconds=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}') gtt_after_load=$(cat $GTT)" >> env.txt
  srv=1
  if [ "$ready" = 1 ]; then
    srv=0
    MODEL_ID=$("$PY" -I -c 'import json;print(json.load(open("serve.models.json"))["data"][0]["id"])' 2>/dev/null)
    echo "reported_model_id=$MODEL_ID" >> env.txt
    "$PY" -I "$SMOKE/serve_smoke.py" --url "$URL" --model "${MODEL_ID:-medgemma-2-26B-A4B-it-Q8_0}" --prompts "$PROMPTS" --ids s01-chat --out text.jsonl > text.log 2>&1 || srv=1
    echo "gtt_after_text=$(cat $GTT)" >> env.txt
    "$PY" -I "$SMOKE/serve_smoke.py" --url "$URL" --model "${MODEL_ID:-medgemma-2-26B-A4B-it-Q8_0}" --prompts "$PROMPTS" --ids s09-image-1120 --image "$IMG" --out image.jsonl > image.log 2>&1 || srv=1
    echo "gtt_after_image=$(cat $GTT)" >> env.txt
    "$PY" -I "$HERE/medq8-speed.py" "$URL" "$IMG" "$SMOKE" 3 "${MODEL_ID:-medgemma-2-26B-A4B-it-Q8_0}" > serve.speed.json 2> speed.err || srv=1
    echo "gtt_after_speed=$(cat $GTT)" >> env.txt
  fi
  kill $RSSP 2>/dev/null
  echo "server_peak_rss_kib=$(cat rss_hwm_kib.txt 2>/dev/null)" >> env.txt
  kill $SP 2>/dev/null
  for i in $(seq 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
  if kill -0 $SP 2>/dev/null; then kill -9 $SP 2>/dev/null; echo "server_exit=killed_after_60s" >> env.txt; srv=1
  else wait $SP 2>/dev/null; echo "server_exit=stopped" >> env.txt; fi
  kill $SAMP 2>/dev/null; trap - EXIT
  sort -k2 -n gtt.tsv | tail -1 > gtt_peak.txt
  echo "serve_rc=$srv" >> env.txt
  exit $srv
); s=$?
echo "serve rc=$s $(date -u +%T)" >> "$OUT/parts.txt"
[ $s = 0 ] || rc=1

# ---- parity ------------------------------------------------------------------------------------------------
P=$OUT/parity
SPEC=$P/batch.spec; : > "$SPEC"; RUNS=""
for id in $IDS; do
  [ -s "$GW/r1/$id.i32" ] && [ -s "$GW/r1/$id.g4lg" ] || { echo "missing R1-Q8 for $id in $GW/r1" | tee -a "$P/probes.log"; rc=1; continue; }
  echo "$GW/r1/$id.i32 1 $GW/gpu/$id-decode.g4lg $GW/gpu/$id.taps" >> "$SPEC"
  echo "$GW/r1/$id.i32 0 $GW/gpu/$id-prefill.g4lg" >> "$SPEC"
  RUNS="$RUNS $id:decode $id:prefill"
done
if [ -s "$SPEC" ]; then
  ( while sleep 1; do echo "$(date +%s) $(cat $GTT)"; done > "$P/gtt.tsv" ) & SAMP=$!
  echo "== batch start $(date -u +%T)" >> "$P/probes.log"
  "$TIME" -v -o "$P/time-batch.txt" "$B/medgemma_gpu_probe" --model "$Q8" --batch "$SPEC" --taps "$TAPS" >> "$P/probes.log" 2>&1
  r=$?
  echo "== batch rc=$r end $(date -u +%T) gtt_after=$(cat $GTT)" >> "$P/probes.log"
  kill $SAMP 2>/dev/null
  sort -k2 -n "$P/gtt.tsv" | tail -1 > "$P/gtt_peak.txt"
  [ $r = 0 ] || rc=1
  summarize() { # id mode candidate [extra compare args]
    local id=$1 mode=$2 cand=$3; shift 3
    "$PY" -I "$SRC/tools/hw/compare_blocks.py" "$GW/r1/$id.g4lg" "$cand" "$@" > "$P/$id-$mode.json" 2> "$P/$id-$mode.err" || { echo "$id $mode compare failed" >> "$P/summary.txt"; rc=1; return; }
    "$PY" -I - "$P/$id-$mode.json" "$id" "$mode" >> "$P/summary.txt" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
diffs = ["pos%d:r1=%d/gpu=%d(r1margin=%.3g)" % (x["position"], x["r1_top1"], x["gpu_top1"], x["r1_margin"])
         for x in d["top1_differences"]]
print("%s %s rows=%d mean_kl=%.3e max_kl=%.3e top1_equal=%s nonfinite=%d top1_differences=[%s]" % (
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
  ( cd "$GW/gpu" && ls -l ) > "$P/gpu-files.txt" 2>&1
  cat "$P/summary.txt" 2>/dev/null
fi
echo "parity rc=$rc $(date -u +%T)" >> "$OUT/parts.txt"

# ---- ops (kernel tripwires, no model) ----------------------------------------------------------------------
for t in attention_ops kernel_ops moe_ops projection_ops; do
  ( cd "$B" && timeout 600 "$B/medgemma_${t}_test" ) > "$OUT/ops/$t.log" 2>&1
  r=$?
  echo "$t rc=$r $(date -u +%T)" >> "$OUT/parts.txt"
  [ $r = 0 ] || rc=1
done
exit $rc
