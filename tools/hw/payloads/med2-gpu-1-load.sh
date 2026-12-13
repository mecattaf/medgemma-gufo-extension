#!/usr/bin/env bash
# medgemma step 1 (load): install the module from the staged source into a fresh store (if absent), then load
# the MedGemma 2 26B-A4B model DIRECTORY (BF16 GGUF + BF16 vision sidecar, over NFS) and run one greedy prompt
# through `gufo prompt`. No --mmproj, no --image-tokens: the provider finds the sidecar and fixes the budget.
# $1 = kit output dir. Env: MODN (modules suffix, default 1). Runs inside the kit (runtime-test --allow-gpu).
set -uo pipefail
OUT=${1:?kit output dir}; KITOUT=$OUT
W=${W:?set W to the work root that holds the staged source, build, sdk and venv}
EXT=$W/medgemma-gufo-extension
M=$W/medgemma-gufo-extension.modules-${MODN:-1}
GUFO=$W/sdk/gufo-0.41.0/bin/gufo
LIB=${LIB:?set LIB to the model directory (BF16 GGUF plus its mmproj sidecar)}
TIME=${TIME:-/usr/bin/time}
CARD=/sys/class/drm/card1/device
mkdir -p "$M/home" "$M/store"
cd "$OUT" || exit 1
if [ ! -d "$M/store/medgemma" ]; then
  "$TIME" -v -o "$OUT/time-install.txt" env HOME=$M/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk \
    GUFO_EXTENSIONS_DIR=$M/store "$GUFO" extension install "$EXT" --yes > "$OUT/install.log" 2>&1
  [ -d "$M/store/medgemma" ] || { echo "module install failed, see install.log" >&2; exit 1; }
fi
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r)"
  echo "gufo $($GUFO --version 2>&1)"
  echo "module $(ls -l $M/store 2>&1 | tr '\n' ' ')"
  cat "$M/store/installed.json" 2>&1
  echo "source head $(git -C "$EXT" rev-parse HEAD 2>/dev/null || cat "$EXT.staged-head.txt" 2>/dev/null)"
  ls -l "$LIB"
  stat -L -c '%n %s %y' "$LIB"/*.gguf
  echo "devices: kfd=[$(ls /dev/kfd 2>/dev/null)] dri=[$(ls /dev/dri 2>/dev/null)]"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "gtt_used=$(cat $CARD/mem_info_gtt_used) vram_used=$(cat $CARD/mem_info_vram_used)"
  grep -E 'MemAvailable|^Cached' /proc/meminfo
} > "$OUT/env.txt" 2>&1
env HOME=$M/home GUFO_EXTENSIONS_DIR=$M/store "$GUFO" diagnose --section extensions --json > "$OUT/diagnose.json" 2> "$OUT/diagnose.err"
( while sleep 1; do echo "$(date +%s) $(cat $CARD/mem_info_gtt_used)"; done > "$OUT/gtt.tsv" ) & SAMP=$!
"$TIME" -v -o "$OUT/time-prompt.txt" env GUFO_EXTENSIONS_DIR=$M/store HOME=$M/home \
  "$GUFO" prompt -v --model "$LIB" -c 131072 --temperature 0 -n 128 \
  -p "Describe the typical findings of lobar pneumonia on a chest X-ray." \
  > "$OUT/prompt.txt" 2> "$OUT/prompt.stderr"
rc=$?
kill $SAMP 2>/dev/null
echo "rc=$rc" >> "$OUT/prompt.txt"
sort -k2 -n "$OUT/gtt.tsv" | tail -1 > "$OUT/gtt_peak.txt"
grep -E 'MemAvailable|^Cached' /proc/meminfo > "$OUT/meminfo-after.txt"
exit $rc
