"""Forced-swap runs vs the device one-call prefill and R1. Usage: python3 -I swapcmp.py GW DIAGOUT RUN..."""
import sys
import numpy as np
GW, OUT, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
def rd(p):
    h = open(p, "rb"); m, v, c, V = np.frombuffer(h.read(16), "<u4"); h.read(4 * int(c))
    return np.frombuffer(h.read(), "<f4").reshape(int(c), int(V))
def ls(x):
    x = np.asarray(x, np.float64); m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))
def kl(a, b):
    a = ls(a); b = ls(b); return (np.exp(a) * (a - b)).sum(-1)
def tr(p):
    h = open(p, "rb"); L, T, H = np.frombuffer(h.read(12), "<u4")
    return np.memmap(p, "<f4", "r", offset=12, shape=(int(L), int(T), int(H)))
r1 = rd(GW + "/r1/e1-chads.g4lg"); dev = rd(GW + "/gpu/diag/e1-chads-prefill.g4lg")
L, T, H = tr(GW + "/r1/e1-chads.trace").shape
taps = np.memmap(GW + "/gpu/diag/e1-chads-prefill.taps", "<f4", "r", shape=(T, L, H)).transpose(1, 0, 2)
r1t = tr(GW + "/r1/e1-chads.trace")
others = [t for t in range(T) if t not in (23, 24)]
def rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)
print("reference rows: KL(R1||device) row23 %.3e row24 %.3e mean %.3e" % (kl(r1, dev)[23], kl(r1, dev)[24], kl(r1, dev).mean()))
for run in runs:
    lg = rd(OUT + "/" + run + "/logits.g4lg"); t = tr(OUT + "/" + run + "/trace.bin")
    a = kl(lg, dev); b = kl(r1, lg)
    print("%s: KL(run||device) row23 %.3e row24 %.3e mean %.3e other-mean %.3e | KL(R1||run) row23 %.3e row24 %.3e mean %.3e" % (
        run, a[23], a[24], a.mean(), a[others].mean(), b[23], b[24], b.mean()))
    for l in (1, 2, 3, 4, 5, 6, 8, 12, 18, 24, 29):
        d = rel(t[l], taps[l]); e = rel(t[l], r1t[l])
        print("   layer %2d residual vs device: row23 %.2e row24 %.2e median-other %.2e | vs R1: row23 %.2e row24 %.2e" % (
            l, d[23], d[24], np.median(d[others]), e[23], e[24]))
