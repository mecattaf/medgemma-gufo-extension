#!/usr/bin/env bash
# g4diag runs, CPU only. $@ = run names: r1fp32 r1half rp-prefill-fp32 rp-prefill-half rp-decode-fp32 rp-p16-fp32
set -uo pipefail
W=<work>
D=$W/medgemma-g4diag
GW=$W/medgemma-gufo-extension.gpu
BF16=<model-dir>/medgemma-2-26B-A4B-it-BF16.gguf
TIME=time
T=$GW/r1/e1-chads.i32
for run in "$@"; do
  case $run in
    r1fp32) a=() ;;
    r1half) a=(--act-half) ;;
    rp-prefill-fp32) a=(--replay $GW/gpu/diag/e1-chads-prefill.taps) ;;
    rp-prefill-half) a=(--replay $GW/gpu/diag/e1-chads-prefill.taps --act-half) ;;
    rp-decode-fp32) a=(--replay $GW/gpu/e1-chads.taps) ;;
    rp-p16-fp32) a=(--replay $GW/gpu/diag/e1-chads-prefill16.taps) ;;
    sw_*) sp=${run#sw_}; sp=${sp//-/,}; a=(--swap ${sp//./:}) ;;
    *) echo "unknown run $run"; exit 2 ;;
  esac
  mkdir -p $D/out/$run
  echo "== $run start $(date -u +%T)"
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=24 "$TIME" -v -o $D/out/$run/time.txt \
    $D/g4diag --model $BF16 --tokens-in $T --out-dir $D/out/$run "${a[@]}" > $D/out/$run/log.txt 2>&1
  echo "== $run rc=$? end $(date -u +%T) $(tail -1 $D/out/$run/log.txt)"
done
