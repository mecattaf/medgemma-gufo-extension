#!/usr/bin/env bash
# lane: cpu
# medgemma G4 diagnostic, CPU only (no GPU, no NPU): g4diag (a twin of the scalar reference with binary16
# projection-input rounding, router and magnitude records, and per-layer replay from device taps) on e1-chads.
# $1 = kit output dir. Env: RUNS (names understood by medgemma-g4diag/run.sh). Maps the BF16 file read-only;
# process memory under 1 GiB.
set -uo pipefail
OUT=${1:?kit output dir}
D=<diag>
{ echo "date $(date -u +%FT%TZ) host $(hostname) runs=${RUNS:?set RUNS}"; sha256sum $D/g4diag $D/src/g4diag.cpp; } > "$OUT/env.txt"
bash --noprofile --norc $D/run.sh $RUNS 2>&1 | tee "$OUT/runs.log"
for r in $RUNS; do cp $D/out/$r/log.txt "$OUT/$r.log" 2>/dev/null; cp $D/out/$r/time.txt "$OUT/$r.time.txt" 2>/dev/null; done
! grep -q "rc=[1-9]" "$OUT/runs.log"
