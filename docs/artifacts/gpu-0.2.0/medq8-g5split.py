"""medgemma-q8 G5: split the image-parity KL by row origin (prompt rows of the one-call prefill, decoded rows).

usage: python3 -I medq8-g5split.py REF.g4lg GPU.g4lg TOKENS.i32 PROMPT_TOKENS
REF = R1-Q8 logits over every position, GPU = the GPU's stored rows, TOKENS = the full token sequence (prompt then
generated), PROMPT_TOKENS = the prompt length (rows at positions < PROMPT_TOKENS came from the prefill forward).
"""
import sys

import numpy as np


def read_g4lg(path):
    with open(path, "rb") as h:
        magic, ver, count, vocab = np.frombuffer(h.read(16), dtype="<u4")
        assert magic == 0x474C3447, path
        pos = np.frombuffer(h.read(4 * int(count)), dtype="<u4").astype(np.int64)
        lg = np.frombuffer(h.read(), dtype="<f4").reshape(int(count), int(vocab))
    return pos, lg


def log_softmax(x):
    x = np.asarray(x, np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


ref_pos, ref = read_g4lg(sys.argv[1])
gpu_pos, gpu = read_g4lg(sys.argv[2])
tokens = np.fromfile(sys.argv[3], dtype="<i4")
prompt = int(sys.argv[4])
index = {int(p): i for i, p in enumerate(ref_pos)}
rows = [index[int(p)] for p in gpu_pos]
a = log_softmax(ref[rows])
b = log_softmax(gpu)
kl = (np.exp(a) * (a - b)).sum(axis=-1)
pre = gpu_pos < prompt
print("G5 rows by origin (GPU logits at positions %d..%d; prompt %d tokens, %d tokens in all)"
      % (gpu_pos[0], gpu_pos[-1], prompt, len(tokens)))
print("prefill rows (%d..%d, computed in the one-call prefill forward): %d rows, mean KL %.4e, max %.4e"
      % (gpu_pos[pre][0], gpu_pos[pre][-1], pre.sum(), kl[pre].mean(), kl[pre].max()))
print("decode rows (%d..%d, one token per forward): %d rows, mean KL %.4e, max %.4e"
      % (gpu_pos[~pre][0], gpu_pos[~pre][-1], (~pre).sum(), kl[~pre].mean(), kl[~pre].max()))
print("all %d rows: mean KL %.6e" % (len(kl), kl.mean()))
order = np.argsort(kl)[-6:]
print("largest rows (KL, position): " + " ".join("(%.4f, %d)" % (kl[i], gpu_pos[i]) for i in order))
gen = tokens[prompt:]
r1_next = np.array([int(np.argmax(ref[index[p]])) for p in range(prompt - 1, prompt - 1 + len(gen))])
print("R1 argmax at positions %d..%d equals the %d tokens the GPU generated greedily: %d / %d"
      % (prompt - 1, prompt - 2 + len(gen), len(gen), int((r1_next == gen).sum()), len(gen)))
