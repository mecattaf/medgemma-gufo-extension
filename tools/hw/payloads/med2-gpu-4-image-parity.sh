#!/usr/bin/env bash
# medgemma step 4 (optional, G5 image parity at 1120 soft tokens): the HIP vision encoder against the scalar
# reference on the sample chest X-ray, then the GPU image prompt (greedy generation, teacher-forced logits from the
# image's closing token on) against the scalar text reference fed the reference encoder rows (--image-embd).
# No limit on a first run: report the numbers. $1 = kit output dir. Env: IMG (default .gpu/img/cxr-pa.png).
# Runs inside the kit (runtime-test --allow-gpu).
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
PY=$W/venv/python/bin/python3
TIME=${TIME:-/usr/bin/time}
CARD=/sys/class/drm/card1/device
D=$GW/img/g5
mkdir -p "$D"
[ -s "$IMG" ] || { echo "no sample image $IMG" >&2; exit 1; }
{
  echo "date $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r)"
  echo "image $(stat -L -c '%n %s' "$IMG") $(sha256sum "$IMG" | cut -d' ' -f1)"
  ls -l "$P"/medgemma_vision_probe "$P"/medgemma_vision_generate_probe "$P"/medgemma_reference_probe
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
# 1. Resize like the prompt builder (1120 soft tokens); prints WIDTH HEIGHT.
"$P/medgemma_vision_probe" --prepare "$IMG" "$D/cxr.rgb" --tokens 1120 > "$OUT/prepare.txt" 2> "$OUT/prepare.err" || { echo "prepare failed" >&2; exit 1; }
read -r WIDTH HEIGHT _ < "$OUT/prepare.txt"
echo "prepared ${WIDTH}x${HEIGHT}" >> "$OUT/g5.log"
# 2. Encoder: scalar reference and HIP together (every GPU stage compared), reference rows saved as G4VE.
step vision-encoder "$P/medgemma_vision_probe" --mmproj "$MMPROJ" --image "$D/cxr.rgb" "$WIDTH" "$HEIGHT" --gpu \
  --output "$D/ref.g4ve" || true
# 3. GPU image prompt: greedy generation plus teacher-forced logits (tokens.i32, gufo.g4lg in out-dir).
mkdir -p "$D/gen"
step generate "$P/medgemma_vision_generate_probe" --model "$BF16" --mmproj "$MMPROJ" --image "$IMG" \
  --image-tokens 1120 --question "Describe this X-ray." --tokens 32 --out-dir "$D/gen" || true
# 4. Reference logits on the same tokens with the reference encoder rows (CPU, single chunk).
if [ -s "$D/gen/tokens.i32" ] && [ -s "$D/ref.g4ve" ]; then
  step reference env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=24 "$P/medgemma_reference_probe" \
    --model "$BF16" --half-kv --tokens-in "$D/gen/tokens.i32" --image-embd "$D/ref.g4ve" \
    --logits-out "$D/ref.g4lg" --tokens-out "$D/ref-tokens.i32" || true
fi
# 5. Compare.
if [ -s "$D/ref.g4lg" ] && [ -s "$D/gen/gufo.g4lg" ]; then
  "$PY" -I "$EXT/tools/compare_logits.py" "$D/ref.g4lg" "$D/gen/gufo.g4lg" > "$OUT/g5-compare.txt" 2>&1 || rc=1
  "$PY" -I "$EXT/tools/hw/compare_blocks.py" "$D/ref.g4lg" "$D/gen/gufo.g4lg" > "$OUT/g5-compare.json" 2>> "$OUT/g5.log" || true
  cat "$OUT/g5-compare.txt"
else
  echo "G5 comparison inputs missing" | tee -a "$OUT/g5.log"; rc=1
fi
( cd "$D" && ls -lR ) > "$OUT/g5-files.txt" 2>&1
exit $rc
