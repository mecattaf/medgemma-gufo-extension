#!/usr/bin/env bash
# medgemma device job: G5 device part (med2-gpu-4-image-parity.sh into <out>/g5), then a prefill diagnostic on one
# load of medgemma_gpu_probe --batch into <out>/diag: e1-chads one-call prefill with residual taps on every layer
# (for the per-layer comparison with R1's trace), and e1-chads / e1-mi-types prefill in chunks of 16 and 8 rows
# (at most 16 rows per forward take the decode projections instead of the binary16 prefill GEMMs; the 16-row run
# with taps), a repeat of the one-call prefill (run-to-run determinism); then the CLI
# route (med2-gpu-1-load.sh into <out>/prompt: `gufo prompt --model <dir>`, one greedy prompt).
# Comparisons run afterwards, off the device. $1 = kit output dir. Env: W, LIB.
set -uo pipefail
OUT=${1:?kit output dir}
W=${W:?set W to the work root}
LIB=${LIB:?set LIB to the model directory}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
P=$W/medgemma-gufo-extension.build/extensions/build/medgemma/build
GW=$W/medgemma-gufo-extension.gpu
TIME=${TIME:-/usr/bin/time}
mkdir -p "$OUT/g5" "$OUT/diag" "$GW/gpu/diag"
W=$W LIB=$LIB bash --noprofile --norc "$HERE/med2-gpu-4-image-parity.sh" "$OUT/g5"; g=$?
echo "g5 rc=$g $(date -u +%T)" >> "$OUT/parts.txt"
S=$OUT/diag/batch.spec
{
  echo "$GW/r1/e1-chads.i32 0 $GW/gpu/diag/e1-chads-prefill.g4lg $GW/gpu/diag/e1-chads-prefill.taps"
  echo "$GW/r1/e1-chads.i32 0 $GW/gpu/diag/e1-chads-prefill-repeat.g4lg"
  echo "$GW/r1/e1-chads.i32 16 $GW/gpu/diag/e1-chads-prefill16.g4lg $GW/gpu/diag/e1-chads-prefill16.taps"
  echo "$GW/r1/e1-chads.i32 8 $GW/gpu/diag/e1-chads-prefill8.g4lg"
  echo "$GW/r1/e1-mi-types.i32 16 $GW/gpu/diag/e1-mi-types-prefill16.g4lg"
} > "$S"
"$TIME" -v -o "$OUT/diag/time-batch.txt" "$P/medgemma_gpu_probe" --model "$LIB/medgemma-2-26B-A4B-it-BF16.gguf" \
  --batch "$S" --taps "$(seq -s, 0 29)" > "$OUT/diag/probes.log" 2>&1; d=$?
echo "diag rc=$d $(date -u +%T)" >> "$OUT/parts.txt"
mkdir -p "$OUT/prompt"
W=$W LIB=$LIB bash --noprofile --norc "$HERE/med2-gpu-1-load.sh" "$OUT/prompt"; c=$?
echo "prompt rc=$c $(date -u +%T)" >> "$OUT/parts.txt"
[ $g = 0 ] && [ $d = 0 ] && [ $c = 0 ]
