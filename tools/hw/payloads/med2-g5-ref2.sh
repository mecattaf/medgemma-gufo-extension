#!/usr/bin/env bash
# lane: cpu
# medgemma, CPU only: forced-swap FP32 forwards for the G4 diagnosis, then the G5 text reference and comparison
# (medgemma-g4diag/cpu2.sh). Exits at once if a copy queued under ref.lock already ran. $1 = kit output dir.
set -uo pipefail
bash --noprofile --norc <diag>/cpu2.sh "${1:?kit output dir}"
