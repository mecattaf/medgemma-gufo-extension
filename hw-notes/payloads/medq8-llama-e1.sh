#!/usr/bin/env bash
# lane: cpu
# medgemma-q8 Q-X2 (information, no limit): llama.cpp b11719 CPU teacher-forced logits on the same Q8_0 file and the
# same token files as R1-Q8, then the comparison against R1-Q8 into $W/medgemma-q8.gpu/r1/llama-vs-r1.txt.
# The tool is built outside the manifest (RECIPES section 6) into $W/medgemma-q8.gpu/llama/llama_logits against the
# existing CPU build in $W/muse-q4-llama (not rebuilt, not written). The file is only mapped (need 8 GiB).
# $1 = kit output dir. IDS default: the three E1 ids. Needs medq8-r1-e1 first.
set -uo pipefail
OUT=${1:?out dir}
W=${W:-/var/tmp/extension-tests}
GW=$W/medgemma-q8.gpu
SRC=${SRC:-$W/medgemma-q8-ref}
MD=${MD:-$GW/model-q8}
Q8=$MD/medgemma-2-26B-A4B-it-Q8_0.gguf
BIN=$GW/llama/llama_logits
PY=$W/venv/python/bin/python3
TIME=/run/current-system/sw/bin/time
IDS=${IDS:-e1-genoa e1-mi-types e1-chads}
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
[ -x "$BIN" ] || { echo "no $BIN (RECIPES section 6)" >&2; exit 1; }
mkdir -p "$GW/llama" "$GW/r1"
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r) ids=$IDS"
  echo "llama.cpp $(cat $W/muse-q4-llama/COMMIT 2>&1)"
  echo "tool $(sha256sum "$BIN")"
  stat -L -c '%n %s %y' "$Q8"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
} > "$OUT/env.txt" 2>&1
rc=0
: > "$GW/r1/llama-vs-r1.txt"
for id in $IDS; do
  [ -s "$GW/r1/$id.i32" ] && [ -s "$GW/r1/$id.g4lg" ] || { echo "$id: no R1-Q8 files" >> "$GW/r1/llama-vs-r1.txt"; rc=1; continue; }
  "$TIME" -v -o "$OUT/time-$id.txt" nice -n 10 "$BIN" --model "$Q8" --tokens "$GW/r1/$id.i32" \
    --output "$GW/llama/$id.g4lg" >> "$OUT/llama.log" 2>&1
  r=$?
  if [ $r != 0 ]; then echo "$id: llama_logits rc=$r (see llama.log)" >> "$GW/r1/llama-vs-r1.txt"; rc=1; continue; fi
  "$PY" -I "$SRC/tools/compare_logits.py" --json "$GW/r1/$id.g4lg" "$GW/llama/$id.g4lg" > "$OUT/$id-vs-r1.json" 2>> "$OUT/llama.log" || { echo "$id: compare failed" >> "$GW/r1/llama-vs-r1.txt"; rc=1; continue; }
  "$PY" -I - "$OUT/$id-vs-r1.json" "$id" >> "$GW/r1/llama-vs-r1.txt" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("%s llama.cpp-b11719-cpu vs R1-Q8 rows=%d mean_kl=%.4e max_kl=%.4e top1_equal=%s max_abs_logit_diff=%.4g" % (
    sys.argv[2], d["rows"], d["kl_mean"], d["kl_max"], d["top1_agreement"], d["max_abs_logit_diff"]))
PYEOF
done
cat "$GW/r1/llama-vs-r1.txt" > "$OUT/llama-vs-r1.txt"
exit $rc
