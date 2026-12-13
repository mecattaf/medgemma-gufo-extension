#!/usr/bin/env bash
# medgemma steps 3 and 2 in one device job (one turn of the device queue): the serve check
# (med2-gpu-3-serve.sh into <out>/serve), then G3/G4 parity (med2-gpu-2-parity.sh into <out>/parity, env IDS),
# then the engine's GPU kernel tripwires (attention, kernel, moe, projection ops tests; no model) into <out>/ops.
# Each of the first two parts loads the model once. $1 = kit output dir. Env: W (work root).
# Runs inside the kit (runtime-test --allow-gpu).
set -uo pipefail
OUT=${1:?kit output dir}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$OUT/serve" "$OUT/parity"
bash --noprofile --norc "$HERE/med2-gpu-3-serve.sh" "$OUT/serve"; s=$?
echo "serve rc=$s $(date -u +%T)" >> "$OUT/parts.txt"
bash --noprofile --norc "$HERE/med2-gpu-2-parity.sh" "$OUT/parity"; p=$?
echo "parity rc=$p $(date -u +%T)" >> "$OUT/parts.txt"
B=${W:?set W to the work root}/medgemma-gufo-extension.build/extensions/build/medgemma/build
mkdir -p "$OUT/ops"
for t in attention_ops kernel_ops moe_ops projection_ops; do
  ( cd "$B" && timeout 600 "$B/medgemma_${t}_test" ) > "$OUT/ops/$t.log" 2>&1
  echo "$t rc=$? $(date -u +%T)" >> "$OUT/parts.txt"
done
[ $s = 0 ] && [ $p = 0 ]
