#!/usr/bin/env bash
# CPU only: forced-swap FP32 forwards of e1-chads, then the G5 text reference (med2-g5-reference.sh) into $O/g5.
# Queued twice (ref.lock and the kit cpu lane); whichever starts first runs it, the other exits.
set -uo pipefail
D=<diag>
O=${1:?out dir}
exec 8>"$D/once.lock"; flock -n 8 || { echo "another copy is running"; exit 0; }
[ -e "$D/once.done" ] && { echo "already done: $(cat $D/once.done)"; exit 0; }
mkdir -p "$O/g5"
{ echo "start $(date -u +%FT%TZ) host $(hostname) kernel $(uname -r)"; sha256sum $D/g4diag $D/src/g4diag.cpp; grep -E "MemAvailable|^Cached" /proc/meminfo; } > "$O/env.txt"
bash --noprofile --norc $D/run.sh sw_2.23.85 sw_2.23.85-5.24.9 > "$O/swaps.log" 2>&1
bash --noprofile --norc <kit>/payloads/med2-g5-reference.sh "$O/g5" > "$O/g5.log" 2>&1; echo "g5 rc=$?" >> "$O/g5.log"
echo "end $(date -u +%FT%TZ)" >> "$O/env.txt"
echo "$O" > "$D/once.done"
