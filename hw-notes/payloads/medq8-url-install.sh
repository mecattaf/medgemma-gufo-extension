#!/usr/bin/env bash
# medgemma-q8: install the TAGGED PUBLIC commit by URL into an EMPTY store (CPU/compile work, not a kit job; run it
# before medq8-url-smoke, from an ordinary shell on compute-host). Usage: REV=<40-hex commit of v0.2.0> medq8-url-install.sh
# Wipes and recreates only $W/medgemma-q8.url-smoke.
set -u
REV=${REV:?REV = the full commit hash the v0.2.0 tag points to}
W=${W:-/var/tmp/extension-tests}; R=$W/medgemma-q8.url-smoke
ls "$W/gpu-kit/STOP" 2>/dev/null && { echo STOP; exit 3; }
rm -rf "$R"; mkdir -p "$R/home" "$R/store" "$R/out" "$R/tmp"
export HOME=$R/home TMPDIR=$R/tmp GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$R/store
s=$(date +%s)
flock -w 7200 "$W/locks/build.lock" systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  "$W/sdk/gufo-0.41.0/bin/gufo" extension install "https://github.com/mecattaf/medgemma-gufo-extension@$REV" --yes > "$R/out/install.log" 2>&1
echo "install rc=$? seconds=$(( $(date +%s)-s )) rev=$REV" >> "$R/out/install.log"
echo "$REV" > "$R/out/rev.txt"
tail -n 3 "$R/out/install.log"
