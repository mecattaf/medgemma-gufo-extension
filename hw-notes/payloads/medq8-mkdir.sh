#!/usr/bin/env bash
# medgemma-q8: create the model directory MD (idempotent). Text file: the Q8_0 GGUF; sidecar: the BF16 mmproj
# (this release serves the BF16 vision sidecar with both text files; the Q8_0 sidecar in QSET is never linked).
# Never pass QSET itself as the model directory.
set -eu
W=${W:-/var/tmp/extension-tests}
QSET=$W/weights-local/gufoext-medgemma-2-26b-a4b-it-q8-gguf
MD=$W/medgemma-q8.gpu/model-q8
MMLOCAL=$W/weights-local/gufoext-medgemma-2-26b-a4b-it-mmproj-bf16/mmproj-medgemma-2-26B-A4B-it-BF16.gguf
MMLIB=/opt/models/weights/gufoext-medgemma-2-26b-a4b-it-bf16-gguf/mmproj-medgemma-2-26B-A4B-it-BF16.gguf
[ -e "$QSET.COMPLETE" ] || { echo "Q8_0 set not complete: $QSET.COMPLETE missing" >&2; exit 1; }
if [ -e "$MMLOCAL" ]; then MM=$MMLOCAL; else MM=$MMLIB; fi
mkdir -p "$MD" "$W/medgemma-q8.gpu/img" "$W/medgemma-q8.gpu/r1" "$W/medgemma-q8.logs"
ln -sfn "$QSET/medgemma-2-26B-A4B-it-Q8_0.gguf" "$MD/medgemma-2-26B-A4B-it-Q8_0.gguf"
ln -sfn "$MM" "$MD/mmproj-medgemma-2-26B-A4B-it-BF16.gguf"
[ -s "$W/medgemma-q8.gpu/img/cxr-pa.png" ] || cp "$W/medgemma-gufo-extension.gpu/img/cxr-pa.png" "$W/medgemma-q8.gpu/img/cxr-pa.png"
ls -lL "$MD"/*.gguf
