#!/usr/bin/env bash
# medgemma step 3 (serve): `gufo serve llm` on the model DIRECTORY at -c 131072 on a free local port with the
# fresh module store; one text chat completion, then one with the sample chest X-ray (tools/hw/serve_smoke.py:
# s01-chat, s09-image-1120); time to first token and decode tokens/s from two streamed requests; peak GTT sampled
# every second and the server's peak RSS; then the server is stopped and its exit confirmed.
# $1 = kit output dir. Env: MODN (default 1), IMG (default the CC0 chest X-ray in .gpu/img).
# The RAM continuation cache is off (--cache-ram-bytes off) so the measured memory is the model and its one session.
# Runs inside the kit (runtime-test --allow-gpu). The module must already be installed (med2-gpu-1-load does it).
set -uo pipefail
OUT=${1:?kit output dir}; KITOUT=$OUT
W=${W:?set W to the work root that holds the staged source, build, sdk and venv}
EXT=$W/medgemma-gufo-extension
GW=$W/medgemma-gufo-extension.gpu
M=$W/medgemma-gufo-extension.modules-${MODN:-1}
GUFO=$W/sdk/gufo-0.41.0/bin/gufo
LIB=${LIB:?set LIB to the model directory (BF16 GGUF plus its mmproj sidecar)}
IMG=${IMG:-$GW/img/cxr-pa.png}
PY=$W/venv/python/bin/python3
CURL=${CURL:-curl}
CARD=/sys/class/drm/card1/device
GTT=$CARD/mem_info_gtt_used
[ -d "$M/store/medgemma" ] || { echo "module not installed in $M/store (run med2-gpu-1-load first)" >&2; exit 1; }
[ -s "$IMG" ] || { echo "no sample image $IMG" >&2; exit 1; }
PORT=$("$PY" -I -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
URL=http://127.0.0.1:$PORT
export HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store
cd "$OUT" || exit 1
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r) port=$PORT"
  echo "gufo $($GUFO --version 2>&1)"
  cat "$M/store/installed.json" 2>&1
  echo "image $(stat -L -c '%n %s' "$IMG") $(sha256sum "$IMG" | cut -d' ' -f1)"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "gtt_used=$(cat $GTT) vram_used=$(cat $CARD/mem_info_vram_used)"
  grep -E 'MemAvailable|^Cached' /proc/meminfo
} > "$OUT/env.txt" 2>&1
( while sleep 1; do echo "$(date +%s) $(cat $GTT)"; done > "$OUT/gtt.tsv" ) & SAMP=$!
t0=$(date +%s.%N)
"$GUFO" serve llm --model "$LIB" --served-model-name medgemma -c 131072 --cache-ram-bytes off --host 127.0.0.1 --port "$PORT" > "$OUT/serve.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; kill $SAMP 2>/dev/null' EXIT
( while kill -0 $SP 2>/dev/null; do
    awk '/^VmHWM:/{print $2}' /proc/$SP/status 2>/dev/null > "$OUT/rss_hwm_kib.txt.tmp" && mv "$OUT/rss_hwm_kib.txt.tmp" "$OUT/rss_hwm_kib.txt"
    sleep 2; done ) & RSSP=$!
ready=0
READY_S=${READY_S:-2700}; ready_by=$(( $(date +%s) + READY_S ))
while [ "$(date +%s)" -lt "$ready_by" ]; do   # up to READY_S seconds: 51 GB over NFS from a busy disk
  if "$CURL" -fsS --max-time 2 "$URL/v1/models" > models.json 2>/dev/null; then ready=1; break; fi
  kill -0 $SP 2>/dev/null || break
  sleep 0.5
done
echo "ready=$ready load_seconds=$(awk -v a=$t0 -v b=$(date +%s.%N) 'BEGIN{printf "%.1f", b-a}') gtt_after_load=$(cat $GTT)" >> env.txt
rc=1
if [ "$ready" = 1 ]; then
  rc=0
  "$PY" -I "$EXT/tools/hw/serve_smoke.py" --url "$URL" --prompts "$EXT/docs/models/medgemma-2-26b-a4b/eval/prompts.json" \
    --ids s01-chat --out "$OUT/text.jsonl" > "$OUT/text.log" 2>&1 || rc=1
  echo "gtt_after_text=$(cat $GTT)" >> env.txt
  "$PY" -I "$EXT/tools/hw/serve_smoke.py" --url "$URL" --prompts "$EXT/docs/models/medgemma-2-26b-a4b/eval/prompts.json" \
    --ids s09-image-1120 --image "$IMG" --out "$OUT/image.jsonl" > "$OUT/image.log" 2>&1 || rc=1
  echo "gtt_after_image=$(cat $GTT)" >> env.txt
  # Speed: streamed requests with prompts the server has not seen (no cache hit); ttft and chunk rate.
  "$PY" -I - "$URL" "$IMG" "$EXT/tools/hw" > "$OUT/speed.json" 2> "$OUT/speed.err" <<'PYEOF' || rc=1
import base64, json, sys
sys.path.insert(0, sys.argv[3])
import serve_smoke
url, img = sys.argv[1], sys.argv[2]
data = "data:image/png;base64," + base64.b64encode(open(img, "rb").read()).decode()
cases = {
    "text": [{"role": "user", "content": "List five common causes of chest pain, one line each."}],
    "image": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data}},
                                            {"type": "text", "text": "What anatomical structures are visible here? Answer in a short list."}]}],
}
out = {}
for name, messages in cases.items():
    r = serve_smoke.stream(url, {"model": "medgemma", "temperature": 0, "max_tokens": 128, "messages": messages})
    usage = r.get("usage") or {}
    dec = max((r["total_s"] or 0) - (r["ttft_s"] or 0), 1e-9)
    n = usage.get("completion_tokens") or r["content_chunks"]
    out[name] = {"ttft_s": r["ttft_s"], "total_s": r["total_s"], "completion_tokens": n,
                 "decode_tok_per_s": (n - 1) / dec if n else None, "usage": usage,
                 "server_timings": r.get("timings"), "finish_reason": r["finish_reason"],
                 "answer_head": (r["message"]["content"] or "")[:200]}
json.dump(out, sys.stdout, indent=1)
PYEOF
  echo "gtt_after_speed=$(cat $GTT)" >> env.txt
fi
kill $RSSP 2>/dev/null
echo "server_peak_rss_kib=$(cat "$OUT/rss_hwm_kib.txt" 2>/dev/null)" >> env.txt
kill $SP 2>/dev/null
for i in $(seq 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
if kill -0 $SP 2>/dev/null; then kill -9 $SP 2>/dev/null; echo "server_exit=killed_after_60s" >> env.txt; rc=1
else wait $SP 2>/dev/null; echo "server_exit=stopped" >> env.txt; fi
kill $SAMP 2>/dev/null; trap - EXIT
sort -k2 -n "$OUT/gtt.tsv" | tail -1 > "$OUT/gtt_peak.txt"
echo "serve_rc=$rc" >> env.txt
exit $rc
