#!/usr/bin/env bash
# lane: cpu
# medgemma-q8 G5, CPU part (no GPU, no NPU): the scalar text reference (--half-kv, FP32 activations) on the GPU image
# prompt's tokens with the reference encoder rows placed on the image soft tokens (--image-embd), one chunk; then
# the logit comparison against the GPU's teacher-forced logits. Needs medq8-gpu-3-image-parity.sh's gen/ output.
# $1 = kit output dir. Maps the 26.9 GB Q8_0 file read-only; process memory a few GiB.
set -uo pipefail
OUT=${1:?kit output dir}
W=${W:-/var/tmp/extension-tests}
EXT=${SRC:-$W/medgemma-q8}
P=${B:-${SRC:-$W/medgemma-q8}.build/extensions/build/medgemma/build}
GW=$W/medgemma-q8.gpu
MD=${MD:-$GW/model-q8}
Q8=$MD/medgemma-2-26B-A4B-it-Q8_0.gguf
PY=$W/venv/python/bin/python3
TIME=/run/current-system/sw/bin/time
D=$GW/img/g5
[ -s "$D/gen/tokens.i32" ] && [ -s "$D/gen/gufo.g4lg" ] && [ -s "$D/ref.g4ve" ] || { echo "G5 inputs missing in $D" >&2; exit 1; }
env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=24 "$TIME" -v -o "$OUT/time-reference.txt" \
  nice -n 10 "$P/medgemma_reference_probe" --model "$Q8" --half-kv --tokens-in "$D/gen/tokens.i32" \
  --image-embd "$D/ref.g4ve" --logits-out "$D/ref.g4lg" --tokens-out "$D/ref-tokens.i32" > "$OUT/reference.log" 2>&1
r=$?
[ $r = 0 ] || { echo "reference rc=$r" >&2; exit $r; }
"$PY" -I "$EXT/tools/hw/compare_blocks.py" "$D/ref.g4lg" "$D/gen/gufo.g4lg" > "$OUT/g5-compare.json" 2> "$OUT/g5-compare.err"
r=$?
cat "$OUT/g5-compare.json"
exit $r
