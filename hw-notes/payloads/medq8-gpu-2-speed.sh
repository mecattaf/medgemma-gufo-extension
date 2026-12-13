#!/usr/bin/env bash
# medgemma-q8 step 2 (speed alone, run when step 1 had an `overlap` file or decoded below 36.0 tok/s):
#   host.txt   read-only host facts (platform profile, GPU power_dpm_force_performance_level, load average);
#              nothing is changed
#   serve      the speed requests of step 1 (text and image), three repeats, through `gufo serve llm` (no
#              --served-model-name), GTT after load and peak, VmHWM, load to ready
#   probe      a 128-token medgemma_gpu_probe decode timing without HTTP (probe/probe-rate.txt)
# $1 = kit output dir. Env: W, SRC, B, MD, MODN, IMG, READY_S.
# Device job, inside the kit (runtime-test --allow-gpu); need = measured peak of step 1 + 2 GiB (34 until measured).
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
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=$W/venv/python/bin/python3
CURL=/run/current-system/sw/bin/curl
TIME=/run/current-system/sw/bin/time
CARD=/sys/class/drm/card1/device
GTT=$CARD/mem_info_gtt_used
Q8=$MD/medgemma-2-26B-A4B-it-Q8_0.gguf
mkdir -p "$OUT/serve" "$OUT/probe"
[ -d "$M/store/medgemma" ] || { echo "module not installed in $M/store" >&2; exit 1; }
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r)"
  echo "platform_profile $(cat /sys/firmware/acpi/platform_profile 2>&1)"
  echo "platform_profile_choices $(cat /sys/firmware/acpi/platform_profile_choices 2>&1)"
  echo "power_dpm_force_performance_level $(cat $CARD/power_dpm_force_performance_level 2>&1)"
  echo "loadavg $(cat /proc/loadavg)"
  grep -E 'MemAvailable|^Cached' /proc/meminfo
  echo "gtt_used=$(cat $GTT) vram_used=$(cat $CARD/mem_info_vram_used)"
} > "$OUT/host.txt" 2>&1
cp "$OUT/host.txt" "$OUT/env.txt"
SMOKE=$OUT/serve/tools; mkdir -p "$SMOKE"; cp "$HERE/medq8-serve_smoke.py" "$SMOKE/serve_smoke.py"
rc=0
S=$OUT/serve
PORT=$("$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
URL=http://127.0.0.1:$PORT
( export HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store
  cd "$S" || exit 1
  ( while sleep 1; do echo "$(date +%s) $(cat $GTT)"; done > gtt.tsv ) & SAMP=$!
  t0=$(date +%s.%N)
  "$GUFO" serve llm --model "$MD" -c 131072 --cache-ram-bytes off --host 127.0.0.1 --port "$PORT" > serve.log 2>&1 &
  SP=$!
  trap 'kill $SP 2>/dev/null; kill $SAMP 2>/dev/null' EXIT
  ( while kill -0 $SP 2>/dev/null; do
      awk '/^VmHWM:/{print $2}' /proc/$SP/status 2>/dev/null > rss_hwm_kib.txt.tmp && mv rss_hwm_kib.txt.tmp rss_hwm_kib.txt
      sleep 2; done ) & RSSP=$!
  ready=0; ready_by=$(( $(date +%s) + ${READY_S:-1200} ))
  while [ "$(date +%s)" -lt "$ready_by" ]; do
    if "$CURL" -fsS --max-time 2 "$URL/v1/models" > serve.models.json 2>/dev/null; then ready=1; break; fi
    kill -0 $SP 2>/dev/null || break
    sleep 0.5
  done
  echo "ready=$ready load_to_ready_seconds=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}') gtt_after_load=$(cat $GTT)" > env.txt
  srv=1
  if [ "$ready" = 1 ]; then
    srv=0
    MODEL_ID=$("$PY" -I -c 'import json;print(json.load(open("serve.models.json"))["data"][0]["id"])' 2>/dev/null)
    echo "reported_model_id=$MODEL_ID" >> env.txt
    "$PY" -I "$HERE/medq8-speed.py" "$URL" "$IMG" "$SMOKE" 3 "${MODEL_ID:-medgemma-2-26B-A4B-it-Q8_0}" > serve.speed.json 2> speed.err || srv=1
    echo "gtt_after_speed=$(cat $GTT) loadavg_after=$(cut -d' ' -f1-3 /proc/loadavg)" >> env.txt
  fi
  kill $RSSP 2>/dev/null
  echo "server_peak_rss_kib=$(cat rss_hwm_kib.txt 2>/dev/null)" >> env.txt
  kill $SP 2>/dev/null
  for i in $(seq 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
  if kill -0 $SP 2>/dev/null; then kill -9 $SP 2>/dev/null; echo "server_exit=killed_after_60s" >> env.txt; srv=1
  else wait $SP 2>/dev/null; echo "server_exit=stopped" >> env.txt; fi
  kill $SAMP 2>/dev/null; trap - EXIT
  sort -k2 -n gtt.tsv | tail -1 > gtt_peak.txt
  exit $srv
); s=$?
echo "serve rc=$s $(date -u +%T)" >> "$OUT/parts.txt"
[ $s = 0 ] || rc=1
# Probe decode timing, no HTTP (the server has exited and released the device): the first 128 tokens of
# tools/hw/e1-long.i32 evaluated one token per call (--chunk 1 = 128 decode steps from depth 0), one load, one
# session. The probe prints "N tokens in T s" for the run (includes the per-step logits copy), so tok/s = 128 / T.
LONG=$SRC/tools/hw/e1-long.i32
[ -s "$LONG" ] || { echo "no $LONG" >> "$OUT/probe/probe.log"; exit 1; }
head -c 512 "$LONG" > "$OUT/probe/tok128.i32"
echo "$OUT/probe/tok128.i32 1 $OUT/probe/decode128.g4lg" > "$OUT/probe/batch.spec"
"$TIME" -v -o "$OUT/probe/time-probe.txt" "$B/medgemma_gpu_probe" --model "$Q8" --batch "$OUT/probe/batch.spec" > "$OUT/probe/probe.log" 2>&1
r=$?
echo "probe rc=$r $(date -u +%T)" >> "$OUT/parts.txt"
[ $r = 0 ] || rc=1
"$PY" -I - "$OUT/probe/probe.log" > "$OUT/probe/probe-rate.txt" <<'PYEOF'
import re, sys
for line in open(sys.argv[1]):
    m = re.search(r"chunk 1: (\d+) tokens in ([0-9.]+) s", line)
    if m:
        n, t = int(m.group(1)), float(m.group(2))
        print("probe_decode_tokens=%d seconds=%.3f tok_per_s=%.2f" % (n, t, n / t))
PYEOF
rm -f "$OUT/probe/decode128.g4lg"
exit $rc
