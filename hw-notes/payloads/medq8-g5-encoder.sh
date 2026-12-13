#!/usr/bin/env bash
# lane: cpu
# medgemma-q8 G5 preparation, CPU only (no GPU, no NPU): resize the sample chest X-ray like the prompt builder at
# 1120 soft tokens and run the scalar reference vision encoder; its rows (ref.g4ve) feed medq8-gpu-3-image-parity.sh
# and medq8-g5-reference.sh. $1 = output dir. Env: IMG (default .gpu/img/cxr-pa.png). About 15 minutes, 3 GiB.
set -uo pipefail
OUT=${1:?output dir}
W=${W:-/var/tmp/extension-tests}
P=${B:-${SRC:-$W/medgemma-q8}.build/extensions/build/medgemma/build}
GW=$W/medgemma-q8.gpu
MD=${MD:-$GW/model-q8}
MMPROJ=$MD/mmproj-medgemma-2-26B-A4B-it-BF16.gguf
IMG=${IMG:-$GW/img/cxr-pa.png}
TIME=/run/current-system/sw/bin/time
D=$GW/img/g5; mkdir -p "$D"
"$P/medgemma_vision_probe" --prepare "$IMG" "$D/cxr.rgb" --tokens 1120 > "$D/prepare.txt" 2> "$D/prepare.err" || exit 1
read -r WIDTH HEIGHT _ < "$D/prepare.txt"
echo "prepared ${WIDTH}x${HEIGHT}" | tee "$OUT/prepare.txt"
env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= "$TIME" -v -o "$OUT/time-ref-encoder.txt" \
  "$P/medgemma_vision_probe" --mmproj "$MMPROJ" --image "$D/cxr.rgb" "$WIDTH" "$HEIGHT" --output "$D/ref.g4ve" \
  > "$OUT/ref-encoder.log" 2>&1
