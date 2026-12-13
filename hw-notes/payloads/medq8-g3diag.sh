#!/usr/bin/env bash
# lane: cpu
# medgemma-q8 Q-G3/Q-G4 diagnosis, CPU only (no GPU, no NPU). Runs g4diag (the 0.1.0 follow-up's diagnostic twin of
# the scalar reference, source in docs/artifacts/gpu-0.1.0-g4-g5/tools/g4diag.cpp; binary copied to $GW/diag) on the
# Q8_0 file, per id in IDS:
#   fp32       full FP32 forward (R1-Q8 arithmetic): router.tsv = the ten largest router logits per layer and row
#   rp-decode  every layer replayed in exact FP32 from the GPU decode run's own input to it (gpu/<id>.taps):
#              trace.bin = one-layer outputs, router.tsv = the routing an exact layer takes on the device's input
# $1 = kit output dir. Maps the 26.9 GB Q8_0 file read-only; process memory about 2 GiB.
set -uo pipefail
OUT=${1:?kit output dir}
W=${W:-/var/tmp/extension-tests}
GW=$W/medgemma-q8.gpu
D=$GW/diag
Q8=$GW/model-q8/medgemma-2-26B-A4B-it-Q8_0.gguf
TIME=/run/current-system/sw/bin/time
IDS=${IDS:-e1-chads e1-mi-types}
RUNS=${RUNS:-fp32 rp-decode}
{ echo "start $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r) ids=$IDS runs=$RUNS"; sha256sum "$D/g4diag"; stat -L -c '%n %s' "$Q8"; } > "$OUT/env.txt" 2>&1
rc=0
for id in $IDS; do
  for run in $RUNS; do
    case $run in
      fp32) a=() ;;
      rp-decode) a=(--replay "$GW/gpu/$id.taps") ;;
      *) echo "unknown run $run"; rc=1; continue ;;
    esac
    o=$D/out/$id-$run; mkdir -p "$o"
    echo "== $id $run start $(date -u +%T)"
    env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=24 "$TIME" -v -o "$o/time.txt" \
      "$D/g4diag" --model "$Q8" --tokens-in "$GW/r1/$id.i32" --out-dir "$o" "${a[@]}" > "$o/log.txt" 2>&1
    r=$?; [ $r = 0 ] || rc=1
    echo "== $id $run rc=$r end $(date -u +%T) $(tail -1 "$o/log.txt")"
  done
done | tee "$OUT/runs.log"
echo "end $(date -u +%FT%TZ)" >> "$OUT/env.txt"
exit $rc
