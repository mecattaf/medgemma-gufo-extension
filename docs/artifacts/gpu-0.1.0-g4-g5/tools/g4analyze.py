"""G4 e1-chads analysis: logits KL per row, per-layer residual differences, replay local errors, routing.

Usage: python3 -I g4analyze.py GW DIAG OUT.json
GW = medgemma .gpu run dir (r1/, gpu/), DIAG = g4diag out dir (r1fp32/, r1half/, rp-*/).
Missing inputs are skipped. Prints a readable report and writes OUT.json.
"""
import json
import os
import sys

import numpy as np

GW, DIAG, OUTP = sys.argv[1], sys.argv[2], sys.argv[3]
ROWS = (23, 24)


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


def p(*names):
    path = os.path.join(*names)
    return path if os.path.exists(path) else None


out = {}
r1_lg = read_g4lg(p(GW, "r1", "e1-chads.g4lg"))[1]
r1_tr = read_trace(p(GW, "r1", "e1-chads.trace"))
L, T, H = r1_tr.shape
others = [t for t in range(T) if t not in ROWS]

logit_sets = {
    "gpu_prefill_0.1.0_run": p(GW, "gpu", "e1-chads-prefill.g4lg"),
    "gpu_prefill": p(GW, "gpu", "diag", "e1-chads-prefill.g4lg"),
    "gpu_prefill_repeat": p(GW, "gpu", "diag", "e1-chads-prefill-repeat.g4lg"),
    "gpu_prefill16": p(GW, "gpu", "diag", "e1-chads-prefill16.g4lg"),
    "gpu_prefill8": p(GW, "gpu", "diag", "e1-chads-prefill8.g4lg"),
    "gpu_decode": p(GW, "gpu", "e1-chads-decode.g4lg"),
    "cpu_fp32_twin": p(DIAG, "r1fp32", "logits.g4lg"),
    "cpu_half_act": p(DIAG, "r1half", "logits.g4lg"),
}
lg = {k: read_g4lg(v)[1] for k, v in logit_sets.items() if v}
print("== logits vs R1 (KL(R1||x) per row)")
out["kl_vs_r1"] = {}
for k, v in lg.items():
    kl = kl_rows(r1_lg, v)
    top = int((r1_lg.argmax(-1) == v.argmax(-1)).sum())
    out["kl_vs_r1"][k] = {"mean": float(kl.mean()), "max": float(kl.max()), "row23": float(kl[23]),
                          "row24": float(kl[24]), "mean_other_rows": float(kl[others].mean()),
                          "top1_agree": top, "rows": int(len(kl)),
                          "identical_to_r1": bool(np.array_equal(r1_lg, v))}
    print("%-24s mean %.3e max %.3e row23 %.3e row24 %.3e other-mean %.3e top1 %d/%d" % (
        k, kl.mean(), kl.max(), kl[23], kl[24], kl[others].mean(), top, len(kl)))
if "cpu_half_act" in lg and "gpu_prefill" in lg:
    kl = kl_rows(lg["cpu_half_act"], lg["gpu_prefill"])
    out["kl_cpu_half_vs_gpu_prefill"] = {"mean": float(kl.mean()), "row23": float(kl[23]), "row24": float(kl[24]),
                                         "mean_other_rows": float(kl[others].mean())}
    print("KL(cpu_half_act || gpu_prefill): mean %.3e row23 %.3e row24 %.3e other-mean %.3e" % (
        kl.mean(), kl[23], kl[24], kl[others].mean()))
if "gpu_prefill" in lg and "gpu_prefill_repeat" in lg:
    same = bool(np.array_equal(lg["gpu_prefill"], lg["gpu_prefill_repeat"]))
    out["gpu_prefill_repeat_bitwise_identical"] = same
    print("one-call prefill repeat bitwise identical:", same)
if "gpu_prefill" in lg and "gpu_prefill_0.1.0_run" in lg:
    out["gpu_prefill_same_as_0.1.0_run"] = bool(np.array_equal(lg["gpu_prefill"], lg["gpu_prefill_0.1.0_run"]))
    print("one-call prefill identical to the 0.1.0 parity run:", out["gpu_prefill_same_as_0.1.0_run"])

# Residual streams after every layer.
streams = {}
if p(GW, "gpu", "diag", "e1-chads-prefill.taps"):
    streams["gpu_prefill"] = read_taps(p(GW, "gpu", "diag", "e1-chads-prefill.taps"), T, L, H)
if p(GW, "gpu", "e1-chads.taps"):
    streams["gpu_decode"] = read_taps(p(GW, "gpu", "e1-chads.taps"), T, L, H)
if p(GW, "gpu", "diag", "e1-chads-prefill16.taps"):
    streams["gpu_prefill16"] = read_taps(p(GW, "gpu", "diag", "e1-chads-prefill16.taps"), T, L, H)
for name in ("r1fp32", "r1half"):
    if p(DIAG, name, "trace.bin"):
        streams["cpu_" + name] = read_trace(p(DIAG, name, "trace.bin"))
out["residual_rel_vs_r1"] = {}
print("== residual after each layer: relative L2 difference from R1 (row23 / row24 / median other rows)")
hdr = "layer " + " ".join("%-29s" % k for k in streams)
print(hdr)
table = {k: np.stack([rel(r1_tr[l], s[l]) for l in range(L)]) for k, s in streams.items()}
for k, t in table.items():
    out["residual_rel_vs_r1"][k] = {"row23": t[:, 23].tolist(), "row24": t[:, 24].tolist(),
                                    "median_other": np.median(t[:, others], axis=1).tolist(),
                                    "max_other": t[:, others].max(axis=1).tolist()}
for l in range(L):
    print("%5d " % l + " ".join("%.2e/%.2e/%.2e    " % (t[l, 23], t[l, 24], np.median(t[l, others]))
                                 for t in table.values()))
if "gpu_prefill" in table and "gpu_decode" in table:
    pre, dec = table["gpu_prefill"], table["gpu_decode"]
    first = {}
    for r in ROWS:
        ratio = pre[:, r] / np.maximum(dec[:, r], 1e-30)
        idx = [l for l in range(L) if ratio[l] > 3.0 and pre[l, r] > pre[l, others].max()]
        first[str(r)] = {"first_layer_prefill_gt_3x_decode_and_gt_all_other_rows": idx[0] if idx else None,
                         "ratio_prefill_over_decode": ratio.tolist()}
    out["first_departure"] = first
    print("first layer where prefill rel > 3x decode rel and > every other row:",
          {r: first[r]["first_layer_prefill_gt_3x_decode_and_gt_all_other_rows"] for r in first})
if "gpu_prefill" in streams and "cpu_r1half" in streams:
    t = np.stack([rel(streams["cpu_r1half"][l], streams["gpu_prefill"][l]) for l in range(L)])
    out["residual_rel_gpu_prefill_vs_cpu_half"] = {"row23": t[:, 23].tolist(), "row24": t[:, 24].tolist(),
                                                   "median_other": np.median(t[:, others], axis=1).tolist()}

# Replay: each layer from the device's input to it; local error of the device's layer output.
print("== replay: device layer output vs one CPU layer on the device's own input (relative L2)")
out["replay"] = {}
for name, taps_key in (("rp-prefill-fp32", "gpu_prefill"), ("rp-prefill-half", "gpu_prefill"),
                       ("rp-decode-fp32", "gpu_decode"), ("rp-p16-fp32", "gpu_prefill16")):
    if not p(DIAG, name, "trace.bin") or taps_key not in streams:
        continue
    rp = read_trace(p(DIAG, name, "trace.bin"))
    s = streams[taps_key]
    t = np.stack([rel(rp[l], s[l]) for l in range(L)])
    out["replay"][name] = {"row23": t[:, 23].tolist(), "row24": t[:, 24].tolist(),
                           "median_other": np.median(t[:, others], axis=1).tolist(),
                           "max_other": t[:, others].max(axis=1).tolist()}
    print(name)
    for l in range(L):
        print("  %2d  row23 %.2e row24 %.2e median-other %.2e max-other %.2e" % (
            l, t[l, 23], t[l, 24], np.median(t[l, others]), t[l, others].max()))


# Routing.
def routes(path):
    d = {}
    with open(path) as h:
        next(h)
        for line in h:
            l, r, k, e, g = line.split()
            d.setdefault((int(l), int(r)), []).append((int(k), int(e), float(g)))
    return {key: sorted(v) for key, v in d.items()}


out["routing"] = {}
if p(DIAG, "r1fp32", "router.tsv"):
    ref = routes(p(DIAG, "r1fp32", "router.tsv"))
    used = 8
    margins = {}
    for r in ROWS:
        rows = []
        for l in range(L):
            v = ref[(l, r)]
            rows.append({"layer": l, "top8": [e for _, e, _ in v[:used]], "logit8": v[used - 1][2],
                         "expert9": v[used][1], "logit9": v[used][2], "margin": v[used - 1][2] - v[used][2]})
        margins[str(r)] = rows
    allm = sorted(((ref[(l, r)][used - 1][2] - ref[(l, r)][used][2]), l, r) for (l, r) in ref)
    out["routing"]["r1_margins_rows_23_24"] = margins
    out["routing"]["r1_smallest_margins_all_rows"] = [{"margin": m, "layer": l, "row": r} for m, l, r in allm[:15]]
    print("== R1 router: 8th-vs-9th logit margin, rows 23/24 (smallest 6 layers each)")
    for r in ROWS:
        for x in sorted(margins[str(r)], key=lambda z: z["margin"])[:6]:
            print("  row %d layer %2d margin %.4f (8th %.4f, 9th expert %d %.4f)" % (
                r, x["layer"], x["margin"], x["logit8"], x["expert9"], x["logit9"]))
    for other in ("r1half", "rp-prefill-fp32", "rp-prefill-half", "rp-decode-fp32"):
        if not p(DIAG, other, "router.tsv"):
            continue
        o = routes(p(DIAG, other, "router.tsv"))
        diffs = []
        for (l, r), v in sorted(ref.items()):
            a = set(e for _, e, _ in v[:used])
            b = set(e for _, e, _ in o[(l, r)][:used])
            if a != b:
                diffs.append({"layer": l, "row": r, "r1_only": sorted(a - b), "other_only": sorted(b - a),
                              "r1_margin": v[used - 1][2] - v[used][2]})
        out["routing"]["set_differences_vs_r1:" + other] = diffs
        print("expert-set differences vs R1 in %s: %d" % (other, len(diffs)))
        for x in diffs[:20]:
            print("   ", x)

# Activation magnitudes (binary16 range is 65504).
if p(DIAG, "r1fp32", "maxabs.tsv"):
    best = {}
    over = []
    with open(p(DIAG, "r1fp32", "maxabs.tsv")) as h:
        next(h)
        for line in h:
            l, r, g, e, m, n = line.split()
            l, r, m, n = int(l), int(r), float(m), int(n)
            key = (g, "rows23_24" if r in ROWS else "other_rows")
            if m > best.get(key, (0, None))[0]:
                best[key] = (m, {"layer": l, "row": r, "expert": int(e)})
            if n:
                over.append({"layer": l, "row": r, "group": g, "expert": int(e), "maxabs": m, "count": n})
    out["maxabs_r1"] = {"%s/%s" % k: {"max": v[0], **v[1]} for k, v in sorted(best.items())}
    out["over_65504_r1"] = over
    print("== largest projection-input magnitudes in R1 (binary16 max 65504)")
    for k, v in sorted(best.items()):
        print("  %-12s %-11s %.4g at %s" % (k[0], k[1], v[0], v[1]))
    print("  values above 65504:", len(over))

json.dump(out, open(OUTP, "w"), indent=1)
