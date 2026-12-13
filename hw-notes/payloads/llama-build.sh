set -e
W=/var/tmp/extension-tests; L=$W/muse-q4-llama; OUT=$W/medgemma-q8.gpu/llama
mkdir -p $OUT
ls $L/build/bin/libggml-{hip,cuda,vulkan,metal,rocm}* 2>/dev/null && { echo GPU backend present; exit 1; }
c++ -std=c++17 -O2 -Wall -o $OUT/llama_logits $W/medgemma-q8-ref/tools/llama_logits.cpp \
  -DGUFO_LLAMA_BACKEND_DIR="\"$L/build/bin\"" -I$L/src/include -I$L/src/ggml/include \
  -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
ls -l $OUT/llama_logits
