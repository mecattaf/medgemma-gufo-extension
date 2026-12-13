#!/usr/bin/env bash
# medgemma steps 3 and 2 in one device job (one turn of the device queue): the serve check
# (med2-gpu-3-serve.sh into <out>/serve), then G3/G4 parity (med2-gpu-2-parity.sh into <out>/parity, env IDS).
# Each part loads the model once. $1 = kit output dir. Runs inside the kit (runtime-test --allow-gpu).
set -uo pipefail
OUT=${1:?kit output dir}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$OUT/serve" "$OUT/parity"
bash --noprofile --norc "$HERE/med2-gpu-3-serve.sh" "$OUT/serve"; s=$?
echo "serve rc=$s $(date -u +%T)" >> "$OUT/parts.txt"
bash --noprofile --norc "$HERE/med2-gpu-2-parity.sh" "$OUT/parity"; p=$?
echo "parity rc=$p $(date -u +%T)" >> "$OUT/parts.txt"
[ $s = 0 ] && [ $p = 0 ]
