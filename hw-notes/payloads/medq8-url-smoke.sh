#!/usr/bin/env bash
# medgemma-q8 evidence d: the tagged public commit, installed by URL into an empty store (medq8-url-install.sh), loads
# the model directory MD (Q8_0 text file + BF16 sidecar) on the GPU and answers one text request.
# Kit step name must contain url-smoke (max 900 s). $1 = kit output dir. Env: W, MD.
set -u
OUT=$1
W=${W:-/var/tmp/extension-tests}
GW=$W/medgemma-q8.gpu
MD=${MD:-$GW/model-q8}
GUFO=$W/sdk/gufo-0.41.0/bin/gufo
PORT=18098; URL=http://127.0.0.1:$PORT
R=$W/medgemma-q8.url-smoke
[ -s "$R/out/install.log" ] || { echo "no install in $R (run medq8-url-install.sh first)" >&2; exit 1; }
cp "$R/out/install.log" "$R/out/rev.txt" "$OUT/" 2>&1
export HOME=$R/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$R/store
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose.json" 2>&1
ls "$R/store" > "$OUT/store.txt" 2>&1
"$GUFO" serve llm --model "$MD" -c 8192 --cache-ram-bytes off --host 127.0.0.1 --port $PORT > "$OUT/serve.log" 2>&1 &
SP=$!; trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
ready=0
for i in $(seq 800); do curl -fsS --max-time 2 $URL/v1/models > "$OUT/models.json" 2>/dev/null && { ready=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
echo ready=$ready after=${i}s > "$OUT/ready.txt"; [ $ready = 1 ] || exit 1
ID=$(python3 -I -c 'import json;print(json.load(open("'"$OUT"'/models.json"))["data"][0]["id"])')
echo "reported_model_id=$ID" >> "$OUT/ready.txt"
curl -sS --max-time 120 $URL/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"'"$ID"'","temperature":0,"max_tokens":48,"messages":[{"role":"user","content":"In one sentence, what is a chest X-ray used for?"}]}' > "$OUT/text.json"
python3 -I -c "
import json
r=json.load(open('$OUT/text.json')); c=r['choices'][0]
print('text',c['finish_reason'],r['usage'],repr(c['message']['content'][:200]))
assert c['message']['content'].strip()
" > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
! grep -q Traceback "$OUT/summary.txt"
