"""medgemma-q8: analyse a GPU-vs-R1-Q8 departure (Q-G3 decode, Q-G4 prefill) with the g4diag runs.

usage: python3 -I medq8-g3analyze.py GW ID [OUT.json]
GW = medgemma-q8 .gpu run dir with r1/ID.{g4lg,trace}, gpu/ID{.taps,-decode.g4lg,-prefill.g4lg},
diag/out/ID-fp32/ and diag/out/ID-rp-decode/ (medq8-g3diag.sh). Missing inputs are skipped.

Reports:
  twin       KL of the g4diag FP32 forward against R1-Q8 (0 when the twin reproduces R1 on this file)
  logits     per-row KL of the GPU decode (and prefill) logits against R1-Q8
  depart     per layer, the GPU decode residual's relative L2 distance from R1-Q8 (median over rows, max, argmax)
  local      per layer, an exact FP32 layer replayed on the GPU's own input against the GPU's output of that layer
             (relative L2, median over rows and max): the device's arithmetic error of that layer alone
  routing    every (layer, row) where the expert set of the FP32 replay on the device's input differs from R1-Q8's,
             with R1-Q8's margin between the last chosen and the first unchosen expert, and that margin's rank
             among all layer-row margins of the prompt
"""
import json
import os
import sys

import numpy as np

GW, ID = sys.argv[1], sys.argv[2]
OUTP = sys.argv[3] if len(sys.argv) > 3 else None
USED = 8


def p(*names):
    path = os.path.join(*names)
    return path if os.path.exists(path) else None


def read_g4lg(path):
    with open(path, "rb") as h:
        magic, ver, count, vocab = np.frombuffer(h.read(16), dtype="<u4")
        assert magic == 0x474C3447, path
        pos = np.frombuffer(h.read(4 * int(count)), dtype="<u4")
        lg = np.frombuffer(h.read(), dtype="<f4").reshape(int(count), int(vocab))
    return pos, lg


def read_trace(path):
    with open(path, "rb") as h:
        L, T, H = [int(x) for x in np.frombuffer(h.read(12), dtype="<u4")]
    return np.memmap(path, dtype="<f4", mode="r", offset=12, shape=(L, T, H))


def read_taps(path, T, L, H):
    return np.memmap(path, dtype="<f4", mode="r", shape=(T, L, H)).transpose(1, 0, 2)


def log_softmax(x):
    x = np.asarray(x, np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def kl_rows(ref, cand):
    a = log_softmax(ref)
    b = log_softmax(cand)
    return (np.exp(a) * (a - b)).sum(axis=-1)


def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(a, axis=-1), 1e-30)


def read_router(path):
    top = {}
    with open(path) as h:
        next(h)
        for line in h:
            layer, row, rank, expert, logit = line.split()
            top.setdefault((int(layer), int(row)), []).append((int(rank), int(expert), float(logit)))
    for key in top:
        top[key].sort()
    return top


out = {"id": ID}
lines = []
r1_lg = read_g4lg(p(GW, "r1", ID + ".g4lg"))[1]
T = r1_lg.shape[0]

twin = p(GW, "diag", "out", ID + "-fp32", "logits.g4lg")
if twin:
    kl = kl_rows(r1_lg, read_g4lg(twin)[1])
    out["twin_kl_mean"] = float(kl.mean())
    out["twin_max_abs_logit_diff"] = float(np.abs(read_g4lg(twin)[1] - r1_lg).max())
    lines.append("twin FP32 forward vs R1-Q8: mean KL %.3e, max |logit diff| %.3e"
                 % (out["twin_kl_mean"], out["twin_max_abs_logit_diff"]))

for mode in ("decode", "prefill"):
    path = p(GW, "gpu", "%s-%s.g4lg" % (ID, mode))
    if not path:
        continue
    lg = read_g4lg(path)[1]
    kl = kl_rows(r1_lg, lg)
    order = np.argsort(-kl)[:5]
    out["kl_" + mode] = {"mean": float(kl.mean()), "per_row": [float(x) for x in kl],
                         "top_rows": [[int(i), float(kl[i])] for i in order]}
    lines.append("%s logits vs R1-Q8: mean KL %.3e; largest rows %s" % (
        mode, kl.mean(), ", ".join("%d:%.3e" % (i, kl[i]) for i in order)))

r1_tr = read_trace(p(GW, "r1", ID + ".trace"))
L, _, H = r1_tr.shape
taps_path = p(GW, "gpu", ID + ".taps")
if taps_path:
    taps = read_taps(taps_path, T, L, H)
    dep = []
    for layer in range(L):
        d = rel(r1_tr[layer], taps[layer])
        dep.append({"layer": layer, "median": float(np.median(d)), "max": float(d.max()), "argmax": int(d.argmax()),
                    "rows_over_1e-3": [int(i) for i in np.nonzero(d > 1e-3)[0]]})
    out["depart"] = dep
    lines.append("decode residual vs R1-Q8 per layer (median / max @row, rows > 1e-3):")
    for x in dep:
        lines.append("  L%02d %.2e / %.2e @%d %s" % (x["layer"], x["median"], x["max"], x["argmax"],
                                                    x["rows_over_1e-3"] if x["rows_over_1e-3"] else ""))
    rp = p(GW, "diag", "out", ID + "-rp-decode", "trace.bin")
    if rp:
        rtr = read_trace(rp)
        loc = []
        for layer in range(L):
            d = rel(rtr[layer], taps[layer])
            loc.append({"layer": layer, "median": float(np.median(d)), "max": float(d.max()), "argmax": int(d.argmax())})
        out["local"] = loc
        worst = max(loc, key=lambda x: x["max"])
        lines.append("local error (FP32 replay of each device layer on its own input vs the device output): "
                     "median over layers of the row-median %.2e; worst %.2e at L%d row %d"
                     % (float(np.median([x["median"] for x in loc])), worst["max"], worst["layer"], worst["argmax"]))
        lines.append("  per layer max: " + " ".join("L%d:%.1e@%d" % (x["layer"], x["max"], x["argmax"]) for x in loc))

r1_router = p(GW, "diag", "out", ID + "-fp32", "router.tsv")
rp_router = p(GW, "diag", "out", ID + "-rp-decode", "router.tsv")
if r1_router:
    ref = read_router(r1_router)
    margins = {k: v[USED - 1][2] - v[USED][2] for k, v in ref.items()}
    ranked = sorted(margins.values())
    out["margin_count"] = len(ranked)
    out["smallest_margins"] = [[k[0], k[1], m] for k, m in sorted(margins.items(), key=lambda kv: kv[1])[:10]]
    lines.append("smallest R1-Q8 router margins (layer, row, margin): " + ", ".join(
        "(%d,%d) %.2e" % (a, b, m) for a, b, m in out["smallest_margins"]))
    if rp_router:
        dev = read_router(rp_router)
        flips = []
        for key in sorted(ref):
            if key not in dev:
                continue
            a = {e for _, e, _ in ref[key][:USED]}
            b = {e for _, e, _ in dev[key][:USED]}
            if a != b:
                m = margins[key]
                flips.append({"layer": key[0], "row": key[1], "r1_only": sorted(a - b), "device_only": sorted(b - a),
                              "r1_margin": m, "margin_rank": 1 + ranked.index(m), "of": len(ranked)})
        out["routing_differences"] = flips
        lines.append("routing differences, FP32 replay on the device's input vs R1-Q8 (%d):" % len(flips))
        for f in flips:
            lines.append("  L%d row %d: R1 %s, device %s, R1 margin %.3e (rank %d of %d)" % (
                f["layer"], f["row"], f["r1_only"], f["device_only"], f["r1_margin"], f["margin_rank"], f["of"]))

print("\n".join(lines))
if OUTP:
    json.dump(out, open(OUTP, "w"), indent=1)
