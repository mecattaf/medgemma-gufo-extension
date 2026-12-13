#!/usr/bin/env bash
# medgemma step 4 (optional, G5 image parity at 1120 soft tokens), GPU part. Device work only:
#   1. the HIP vision encoder on the sample chest X-ray, its final embeddings compared with the scalar reference
#      encoder's rows (ref.g4ve, made beforehand on the CPU by med2-g5-encoder.sh);
#   2. the GPU image prompt: greedy generation, then teacher-forced logits from the image's closing token on.
# The scalar text reference fed the reference encoder rows (--image-embd) runs afterwards on the CPU lane
# (med2-g5-reference.sh), which also writes the comparison. No limit on a first run: report the numbers.
# $1 = kit output dir. Env: IMG (default .gpu/img/cxr-pa.png). Runs inside the kit (runtime-test --allow-gpu).
set -uo pipefail
OUT=${1:?kit output dir}; KITOUT=$OUT
W=${W:?set W to the work root that holds the staged source, build, sdk and venv}
EXT=$W/medgemma-gufo-extension
P=$W/medgemma-gufo-extension.build/extensions/build/medgemma/build
GW=$W/medgemma-gufo-extension.gpu
LIB=${LIB:?set LIB to the model directory (BF16 GGUF plus its mmproj sidecar)}
BF16=$LIB/medgemma-2-26B-A4B-it-BF16.gguf
MMPROJ=$LIB/mmproj-medgemma-2-26B-A4B-it-BF16.gguf
IMG=${IMG:-$GW/img/cxr-pa.png}
TIME=${TIME:-/usr/bin/time}
CARD=/sys/class/drm/card1/device
D=$GW/img/g5
[ -s "$D/ref.g4ve" ] && [ -s "$D/cxr.rgb" ] && [ -s "$D/prepare.txt" ] || { echo "run med2-g5-encoder.sh first" >&2; exit 1; }
read -r WIDTH HEIGHT _ < "$D/prepare.txt"
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r)"
  echo "image $(stat -L -c '%n %s' "$IMG") $(sha256sum "$IMG" | cut -d' ' -f1) prepared ${WIDTH}x${HEIGHT}"
  ls -l "$P"/medgemma_vision_probe "$P"/medgemma_vision_generate_probe
  stat -L -c '%n %s %y' "$BF16" "$MMPROJ"
  echo "load $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "gtt_used=$(cat $CARD/mem_info_gtt_used) vram_used=$(cat $CARD/mem_info_vram_used)"
  grep -E 'MemAvailable|^Cached' /proc/meminfo
} > "$OUT/env.txt" 2>&1
rc=0
step() { # name, then command
  local name=$1; shift
  echo "== $name start $(date -u +%T)" >> "$OUT/g5.log"
  "$TIME" -v -o "$OUT/time-$name.txt" "$@" >> "$OUT/g5.log" 2>&1
  local r=$?
  echo "== $name rc=$r end $(date -u +%T)" >> "$OUT/g5.log"
  [ $r = 0 ] || rc=1
  return $r
}
( while sleep 1; do echo "$(date +%s) $(cat $CARD/mem_info_gtt_used)"; done > "$OUT/gtt.tsv" ) & SAMP=$!
# 1. HIP encoder only; its final embeddings against the reference rows.
step vision-encoder "$P/medgemma_vision_probe" --mmproj "$MMPROJ" --image "$D/cxr.rgb" "$WIDTH" "$HEIGHT" --gpu \
  --no-reference --compare "$D/ref.g4ve" || true
# 2. GPU image prompt: greedy generation plus teacher-forced logits (tokens.i32, gufo.g4lg in out-dir).
rm -rf "$D/gen"; mkdir -p "$D/gen"
step generate "$P/medgemma_vision_generate_probe" --model "$BF16" --mmproj "$MMPROJ" --image "$IMG" \
  --image-tokens 1120 --question "Describe this X-ray." --tokens 32 --out-dir "$D/gen" || true
kill $SAMP 2>/dev/null
sort -k2 -n "$OUT/gtt.tsv" | tail -1 > "$OUT/gtt_peak.txt"
( cd "$D" && ls -lR ) > "$OUT/g5-files.txt" 2>&1
exit $rc
