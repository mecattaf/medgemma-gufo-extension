#!/usr/bin/env python3
"""tools/compare_logits.py's metrics, computed in blocks of rows, plus the
G3 top-1 listing and an optional per-layer residual comparison.

Local GPU-lane helper (dropped with the other local files before an offer).
compare_logits.py holds several float64 copies of every common row at once,
about 15 GB for the 1542-row conversation; this computes the same numbers
(same read(), same formulas, KL(reference || candidate) in nats at
temperature 1) a block at a time, so it runs under a 16 GiB cap.

    python3 -I compare_blocks.py REF.g4lg CAND.g4lg [--trace R1.trace
        --taps GPU.taps] > result.json

--trace is medgemma_reference_probe --trace-out (u32 layers, tokens, hidden;
then [layer][token][hidden] float32); --taps is medgemma_gpu_probe --taps-out
with every layer tapped ([token][layer][hidden] float32). Both hold the
residual after each layer's output scale.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from compare_logits import log_softmax, read  # noqa: E402


def residuals(trace_path: str, taps_path: str, positions: list[int]) -> dict:
    with open(trace_path, "rb") as handle:
        layers, tokens, hidden = np.frombuffer(handle.read(12), dtype="<u4")
    ref = np.memmap(trace_path, dtype="<f4", mode="r", offset=12,
                    shape=(int(layers), int(tokens), int(hidden)))
    cand = np.memmap(taps_path, dtype="<f4", mode="r",
                     shape=(int(tokens), int(layers), int(hidden)))
    per_layer = []
    for layer in range(int(layers)):
        a = np.asarray(ref[layer], dtype=np.float64)
        b = np.asarray(cand[:, layer, :], dtype=np.float64)
        rel = np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(a, axis=-1), 1e-30)
        per_layer.append({"layer": layer, "rel_mean": float(rel.mean()),
                          "rel_max": float(rel.max()), "rel_max_position": int(rel.argmax())})
    at = {}
    for p in positions:
        at[str(p)] = [float(np.linalg.norm(np.asarray(ref[l, p], np.float64) - cand[p, l])
                            / max(np.linalg.norm(np.asarray(ref[l, p], np.float64)), 1e-30))
                      for l in range(int(layers))]
    return {"layers": int(layers), "tokens": int(tokens), "hidden": int(hidden),
            "per_layer": per_layer, "rel_by_layer_at_top1_differences": at}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--block", type=int, default=64)
    parser.add_argument("--trace")
    parser.add_argument("--taps")
    args = parser.parse_args()
    ref_pos, ref = read(args.reference)
    cand_pos, cand = read(args.candidate)
    common, ri, ci = np.intersect1d(ref_pos, cand_pos, return_indices=True)
    if common.size == 0:
        raise SystemExit("no common positions")
    kl = np.empty(common.size)
    tv = np.empty(common.size)
    top1 = np.empty(common.size, dtype=bool)
    max_abs = 0.0
    nonfinite = 0
    differences = []
    for s in range(0, common.size, args.block):
        e = min(s + args.block, common.size)
        r = ref[ri[s:e]]
        c = cand[ci[s:e]]
        lp = log_softmax(r)
        lq = log_softmax(c)
        p = np.exp(lp)
        kl[s:e] = (p * (lp - lq)).sum(axis=-1)
        tv[s:e] = 0.5 * np.abs(p - np.exp(lq)).sum(axis=-1)
        ra = r.argmax(axis=-1)
        ca = c.argmax(axis=-1)
        top1[s:e] = ra == ca
        max_abs = max(max_abs, float(np.abs(r - c).max()))
        nonfinite += int((~np.isfinite(c)).sum())
        for j in np.nonzero(ra != ca)[0]:
            order = np.argsort(r[j])[-2:][::-1]
            corder = np.argsort(c[j])[-2:][::-1]
            differences.append({
                "position": int(common[s + j]),
                "r1_top1": int(order[0]), "r1_top2": int(order[1]),
                "r1_margin": float(r[j, order[0]] - r[j, order[1]]),
                "gpu_top1": int(corder[0]), "gpu_top2": int(corder[1]),
                "gpu_margin": float(c[j, corder[0]] - c[j, corder[1]]),
                "kl": float(kl[s + j]),
            })
    result = {
        "rows": int(common.size),
        "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
        "kl_max_position": int(common[int(kl.argmax())]),
        "tv_mean": float(tv.mean()), "tv_max": float(tv.max()),
        "top1_agreement": f"{int(top1.sum())}/{top1.size}",
        "max_abs_logit_diff": max_abs,
        "nonfinite": nonfinite,
        "top1_differences": differences,
        "reference": os.path.basename(args.reference),
        "candidate": os.path.basename(args.candidate),
    }
    if args.trace and args.taps:
        result["residuals"] = residuals(args.trace, args.taps,
                                        [d["position"] for d in differences])
    json.dump(result, sys.stdout, indent=1)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
