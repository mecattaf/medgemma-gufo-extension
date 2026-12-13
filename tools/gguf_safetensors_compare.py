#!/usr/bin/env python3
"""Compare a Gemma 4 GGUF conversion with the safetensors it was made from.

Maps every tensor of Google's checkpoint to its GGUF name by the rules of
llama.cpp's Gemma 4 converter (see RULES below), then for each pair:

- compares the shape (GGUF dimensions reversed, after the converter's
  reshape where it has one);
- compares the payload: a BF16 GGUF tensor must hold the official BF16
  bytes unchanged; an F32 GGUF tensor must hold the official BF16 values
  widened to F32 exactly (BF16 bits shifted left by 16);
- for every BF16 GGUF tensor, counts the values the gemma4 engine's
  load-time binary16 rewrite can round (0 < |x| < 2^-17; an upper bound,
  as a value whose low mantissa bits are zero converts exactly), flush to
  zero (0 < |x| <= 2^-25) or overflow (|x| > 65504), and the largest |x|
  (EVAL.md gate G0).

Tensors the converter generates (rope_freqs) are checked against the value
the converter writes. Reads stream in chunks, so memory stays at a few
hundred MB per worker. Per-tensor results append to a JSONL progress file,
so a run can stop after --budget-seconds and a later run resumes; --report
writes the summary from the progress file once every tensor is done.

    python3 -I tools/gguf_safetensors_compare.py \\
      --official DIR_WITH_SAFETENSORS --gguf MODEL-BF16.gguf \\
      --mmproj MMPROJ-BF16.gguf --progress progress.jsonl \\
      [--budget-seconds 600] [--jobs 4] [--report report.json]

Standard library and numpy only. Nothing is written next to the inputs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

CHUNK = 32 << 20  # bytes per read

# llama.cpp 05446fd8bd13905421743c10e7311f5915ca9501, the commit ggml-org's
# convert.log names. conversion/gemma.py: Gemma4Model (norm_shift 0, so no +1
# on norms; router.scale -> ffn_gate_inp.scale; per_expert_scale ->
# ffn_down_exps.scale; rope_freqs generated), Gemma3Model.modify_tensors
# (token_embd truncated to the tokenizer's size), Gemma4VisionAudioModel
# (patch_embedder.input_proj reshaped and permuted; position table forced
# F32). gguf-py/gguf/tensor_mapping.py: the names below.
TEXT_PREFIX = "model.language_model."
TEXT_RULES = [
    (r"embed_tokens\.weight", "token_embd.weight"),
    (r"norm\.weight", "output_norm.weight"),
    (r"layers\.(\d+)\.input_layernorm\.weight", "blk.{}.attn_norm.weight"),
    (r"layers\.(\d+)\.layer_scalar", "blk.{}.layer_output_scale.weight"),
    (r"layers\.(\d+)\.mlp\.down_proj\.weight", "blk.{}.ffn_down.weight"),
    (r"layers\.(\d+)\.mlp\.gate_proj\.weight", "blk.{}.ffn_gate.weight"),
    (r"layers\.(\d+)\.mlp\.up_proj\.weight", "blk.{}.ffn_up.weight"),
    (r"layers\.(\d+)\.post_attention_layernorm\.weight", "blk.{}.post_attention_norm.weight"),
    (r"layers\.(\d+)\.post_feedforward_layernorm\.weight", "blk.{}.post_ffw_norm.weight"),
    (r"layers\.(\d+)\.post_feedforward_layernorm_1\.weight", "blk.{}.post_ffw_norm_1.weight"),
    (r"layers\.(\d+)\.post_feedforward_layernorm_2\.weight", "blk.{}.post_ffw_norm_2.weight"),
    (r"layers\.(\d+)\.pre_feedforward_layernorm\.weight", "blk.{}.ffn_norm.weight"),
    (r"layers\.(\d+)\.pre_feedforward_layernorm_2\.weight", "blk.{}.pre_ffw_norm_2.weight"),
    (r"layers\.(\d+)\.router\.per_expert_scale", "blk.{}.ffn_down_exps.scale"),
    (r"layers\.(\d+)\.router\.proj\.weight", "blk.{}.ffn_gate_inp.weight"),
    (r"layers\.(\d+)\.router\.scale", "blk.{}.ffn_gate_inp.scale"),
    (r"layers\.(\d+)\.self_attn\.q_norm\.weight", "blk.{}.attn_q_norm.weight"),
    (r"layers\.(\d+)\.self_attn\.k_norm\.weight", "blk.{}.attn_k_norm.weight"),
    (r"layers\.(\d+)\.self_attn\.q_proj\.weight", "blk.{}.attn_q.weight"),
    (r"layers\.(\d+)\.self_attn\.k_proj\.weight", "blk.{}.attn_k.weight"),
    (r"layers\.(\d+)\.self_attn\.v_proj\.weight", "blk.{}.attn_v.weight"),
    (r"layers\.(\d+)\.self_attn\.o_proj\.weight", "blk.{}.attn_output.weight"),
    (r"layers\.(\d+)\.experts\.gate_up_proj", "blk.{}.ffn_gate_up_exps.weight"),
    (r"layers\.(\d+)\.experts\.down_proj", "blk.{}.ffn_down_exps.weight"),
]
VISION_RULES = [
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.input_layernorm\.weight", "v.blk.{}.ln1.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.post_attention_layernorm\.weight", "v.blk.{}.attn_post_norm.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.pre_feedforward_layernorm\.weight", "v.blk.{}.ln2.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.post_feedforward_layernorm\.weight", "v.blk.{}.ffn_post_norm.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.self_attn\.q_norm\.weight", "v.blk.{}.attn_q_norm.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.self_attn\.k_norm\.weight", "v.blk.{}.attn_k_norm.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.self_attn\.q_proj\.linear\.weight", "v.blk.{}.attn_q.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.self_attn\.k_proj\.linear\.weight", "v.blk.{}.attn_k.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.self_attn\.v_proj\.linear\.weight", "v.blk.{}.attn_v.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.self_attn\.o_proj\.linear\.weight", "v.blk.{}.attn_out.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.mlp\.gate_proj\.linear\.weight", "v.blk.{}.ffn_gate.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.mlp\.up_proj\.linear\.weight", "v.blk.{}.ffn_up.weight"),
    (r"model\.vision_tower\.encoder\.layers\.(\d+)\.mlp\.down_proj\.linear\.weight", "v.blk.{}.ffn_down.weight"),
    (r"model\.vision_tower\.patch_embedder\.input_proj\.weight", "v.patch_embd.weight"),
    (r"model\.vision_tower\.patch_embedder\.position_embedding_table", "v.position_embd.weight"),
    (r"model\.vision_tower\.std_bias", "v.std_bias"),
    (r"model\.vision_tower\.std_scale", "v.std_scale"),
    (r"model\.embed_vision\.embedding_projection\.weight", "mm.input_projection.weight"),
]

GGML = {0: ("F32", 4), 1: ("F16", 2), 30: ("BF16", 2)}

# Binary16 rewrite thresholds on |x| as BF16 bit patterns (sign cleared).
BF16_2M17 = 0x3700   # 2^-17: smallest magnitude binary16 holds exactly
BF16_2M25 = 0x3300   # 2^-25: at or below rounds to zero
BF16_65536 = 0x4780  # first BF16 magnitude above 65504 (binary16 max)
BF16_INF = 0x7F80


def tensor_class(gguf_name: str) -> str:
    n = re.sub(r"\.\d+\.", ".N.", gguf_name)
    if n.startswith("v.") or n.startswith("mm."):
        if n.endswith(("norm.weight", "ln1.weight", "ln2.weight")) or n in ("v.std_bias", "v.std_scale"):
            return "vision-norm-scale"
        if n in ("v.patch_embd.weight", "v.position_embd.weight"):
            return "vision-embedding"
        return "vision-matrix"
    if n == "token_embd.weight":
        return "embedding"
    if n == "rope_freqs.weight":
        return "generated"
    if "_exps.weight" in n:
        return "experts"
    if n.endswith(("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                   "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")):
        return "projection"
    if n.endswith("ffn_gate_inp.weight"):
        return "router"
    return "norm-scale"


def map_name(official: str) -> tuple[str, str] | None:
    """(file key, GGUF name) for an official tensor name, or None."""
    if official.startswith(TEXT_PREFIX):
        rest = official[len(TEXT_PREFIX):]
        for pattern, target in TEXT_RULES:
            m = re.fullmatch(pattern, rest)
            if m:
                return "gguf", target.format(*m.groups())
        return None
    for pattern, target in VISION_RULES:
        m = re.fullmatch(pattern, official)
        if m:
            return "mmproj", target.format(*m.groups())
    return None


def read_safetensors(directory: Path) -> dict:
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    out = {}
    for shard in shards:
        path = directory / shard
        with path.open("rb") as handle:
            n = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(n))
        base = 8 + n
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            out[name] = {"path": str(path), "dtype": info["dtype"], "shape": info["shape"],
                         "offset": base + start, "nbytes": end - start}
    index_names = set(index["weight_map"])
    if index_names != set(out):
        raise SystemExit(f"index and shard headers disagree: {sorted(index_names ^ set(out))[:5]}")
    for name, shard in index["weight_map"].items():
        if Path(out[name]["path"]).name != shard:
            raise SystemExit(f"{name}: index says {shard}, header found in {out[name]['path']}")
    return out


def read_gguf(path: Path) -> dict:
    with path.open("rb") as handle:
        size = 64 << 20
        data = handle.read(size)
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise SystemExit(f"{path}: header larger than {size} bytes")
        out = data[pos:pos + n]
        pos += n
        return out

    def u32() -> int:
        return struct.unpack("<I", take(4))[0]

    def u64() -> int:
        return struct.unpack("<Q", take(8))[0]

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    alignment = 32

    def value(tag: int):
        if tag == 8:
            return take(u64())
        if tag == 9:
            etype, count = u32(), u64()
            for _ in range(count):
                value(etype)
            return None
        raw = take(sizes[tag])
        return int.from_bytes(raw, "little") if tag in (4, 10) else raw

    if take(4) != b"GGUF":
        raise SystemExit(f"{path}: not a GGUF file")
    u32()
    n_tensors, n_kv = u64(), u64()
    for _ in range(n_kv):
        key = take(u64()).decode()
        v = value(u32())
        if key == "general.alignment":
            alignment = v
    tensors = {}
    for _ in range(n_tensors):
        name = take(u64()).decode()
        dims = [u64() for _ in range(u32())]
        gtype = u32()
        offset = u64()
        if gtype not in GGML:
            raise SystemExit(f"{path}: {name} has type {gtype}, not F32/F16/BF16")
        tname, width = GGML[gtype]
        count = 1
        for d in dims:
            count *= d
        tensors[name] = {"dims": dims, "type": tname, "offset": offset, "nbytes": count * width}
    data_start = (pos + alignment - 1) // alignment * alignment
    file_size = path.stat().st_size
    for name, t in tensors.items():
        t["offset"] += data_start
        t["path"] = str(path)
        if t["offset"] + t["nbytes"] > file_size:
            raise SystemExit(f"{path}: {name} runs past the end of the file")
    return tensors


def read_exact(handle, offset: int, n: int) -> bytes:
    handle.seek(offset)
    out = handle.read(n)
    if len(out) != n:
        raise IOError(f"short read at {offset}: {len(out)} of {n}")
    return out


def census_init() -> dict:
    return {"values": 0, "zero": 0, "below_2m17": 0, "to_zero": 0, "above_65504": 0,
            "inf_nan": 0, "max_abs_bits": 0}


def census_add(c: dict, raw: bytes) -> None:
    u = np.frombuffer(raw, dtype="<u2") & 0x7FFF
    c["values"] += int(u.size)
    c["zero"] += int(np.count_nonzero(u == 0))
    small = u < BF16_2M17
    c["below_2m17"] += int(np.count_nonzero(small)) - int(np.count_nonzero(u == 0))
    c["to_zero"] += int(np.count_nonzero(u <= BF16_2M25)) - int(np.count_nonzero(u == 0))
    finite = u < BF16_INF
    c["inf_nan"] += int(u.size - np.count_nonzero(finite))
    c["above_65504"] += int(np.count_nonzero((u >= BF16_65536) & finite))
    if np.any(finite):
        c["max_abs_bits"] = max(c["max_abs_bits"], int(u[finite].max()))


def bf16_bits_to_float(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def official_shape_after_transform(name: str, shape: list[int]) -> list[int]:
    if name.endswith("patch_embedder.input_proj.weight"):
        n_embd, ksq_c = shape
        p = int(round((ksq_c // 3) ** 0.5))
        return [n_embd, 3, p, p]
    if shape == []:
        return [1]
    return list(shape)


def compare_pair(official_name: str, src: dict, gguf_name: str, dst: dict) -> dict:
    t0 = time.monotonic()
    result = {"official": official_name, "gguf": gguf_name, "class": tensor_class(gguf_name),
              "official_dtype": src["dtype"], "official_shape": src["shape"],
              "gguf_type": dst["type"], "gguf_dims": dst["dims"]}
    want_shape = official_shape_after_transform(official_name, src["shape"])
    result["shape_equal"] = list(reversed(dst["dims"])) == want_shape
    if src["dtype"] != "BF16":
        result["payload"] = f"official dtype {src['dtype']} not handled"
        result["equal"] = False
        return result
    permute = official_name.endswith("patch_embedder.input_proj.weight")
    with open(src["path"], "rb") as fs, open(dst["path"], "rb") as fd:
        if dst["type"] == "BF16" and not permute:
            result["method"] = "bytes"
            if src["nbytes"] != dst["nbytes"]:
                result["equal"] = False
                result["payload"] = f"sizes differ: {src['nbytes']} vs {dst['nbytes']}"
                return result
            census = census_init()
            mismatches = 0
            first = None
            done = 0
            hs, hd = hashlib.sha256(), hashlib.sha256()
            while done < src["nbytes"]:
                n = min(CHUNK, src["nbytes"] - done)
                a = read_exact(fs, src["offset"] + done, n)
                b = read_exact(fd, dst["offset"] + done, n)
                hs.update(a)
                hd.update(b)
                if a != b:
                    av = np.frombuffer(a, dtype="<u2")
                    bv = np.frombuffer(b, dtype="<u2")
                    diff = np.flatnonzero(av != bv)
                    mismatches += int(diff.size)
                    if first is None:
                        first = done // 2 + int(diff[0])
                census_add(census, b)
                done += n
            result["equal"] = mismatches == 0
            result["mismatched_values"] = mismatches
            if first is not None:
                result["first_mismatch_element"] = first
            result["sha256_official"] = hs.hexdigest()
            result["sha256_gguf"] = hd.hexdigest()
            census["max_abs"] = bf16_bits_to_float(census["max_abs_bits"])
            result["census"] = census
        else:
            a = np.frombuffer(read_exact(fs, src["offset"], src["nbytes"]), dtype="<u2")
            b_raw = read_exact(fd, dst["offset"], dst["nbytes"])
            if permute:
                n_embd, ksq_c = src["shape"]
                p = int(round((ksq_c // 3) ** 0.5))
                a = a.reshape(n_embd, p, p, 3).transpose(0, 3, 1, 2).copy()
                result["transform"] = "reshape [n_embd, p, p, 3] then permute (0, 3, 1, 2)"
            if dst["type"] == "F32":
                result["method"] = "BF16 widened to F32, bit-exact"
                want = (a.astype("<u4") << 16).ravel()
                got = np.frombuffer(b_raw, dtype="<u4")
            else:
                result["method"] = "bytes after transform"
                want = a.ravel()
                got = np.frombuffer(b_raw, dtype="<u2")
            if want.size != got.size:
                result["equal"] = False
                result["payload"] = f"element counts differ: {want.size} vs {got.size}"
                return result
            diff = np.flatnonzero(want != got)
            result["equal"] = diff.size == 0
            result["mismatched_values"] = int(diff.size)
            if diff.size:
                result["first_mismatch_element"] = int(diff[0])
            if dst["type"] == "BF16":
                census = census_init()
                census_add(census, b_raw)
                census["max_abs"] = bf16_bits_to_float(census["max_abs_bits"])
                result["census"] = census
    result["bytes_read"] = src["nbytes"] + dst["nbytes"]
    result["seconds"] = round(time.monotonic() - t0, 3)
    return result


def check_generated(name: str, dst: dict, config: dict) -> dict:
    """rope_freqs: [1.0] * n_rot + [1e30] * n_unrot (Gemma4Model.generate_extra_tensors)."""
    text = config.get("text_config", config)
    full = text["rope_parameters"]["full_attention"]
    head_dim_full = text["global_head_dim"]
    n_rot = int(head_dim_full * full["partial_rotary_factor"] / 2)
    n_unrot = int(head_dim_full / 2) - n_rot
    want = np.array([1.0] * n_rot + [1e30] * n_unrot, dtype="<f4")
    with open(dst["path"], "rb") as fd:
        got = np.frombuffer(read_exact(fd, dst["offset"], dst["nbytes"]), dtype="<f4")
    equal = got.shape == want.shape and bool(np.all(got.view("<u4") == want.view("<u4")))
    return {"official": None, "gguf": name, "class": "generated", "gguf_type": dst["type"],
            "gguf_dims": dst["dims"], "shape_equal": list(reversed(dst["dims"])) == [n_rot + n_unrot],
            "method": f"generated: [1.0] x {n_rot} + [1e30] x {n_unrot} from config "
                      f"(global_head_dim {head_dim_full}, partial_rotary_factor {full['partial_rotary_factor']})",
            "equal": equal, "bytes_read": dst["nbytes"], "seconds": 0.0}


def build_pairs(args) -> tuple[list, list, dict, dict]:
    official = read_safetensors(args.official)
    files = {"gguf": read_gguf(args.gguf)}
    if args.mmproj:
        files["mmproj"] = read_gguf(args.mmproj)
    pairs, problems = [], []
    claimed = {key: set() for key in files}
    for name in sorted(official):
        mapped = map_name(name)
        if mapped is None:
            problems.append({"official": name, "problem": "no converter rule"})
            continue
        key, gname = mapped
        if key not in files:
            continue
        if gname not in files[key]:
            problems.append({"official": name, "gguf": gname, "problem": f"absent from {key}"})
            continue
        if gname in claimed[key]:
            problems.append({"official": name, "gguf": gname, "problem": "two official tensors map here"})
            continue
        claimed[key].add(gname)
        pairs.append((name, official[name], gname, files[key][gname]))
    generated = []
    for key, tensors in files.items():
        for gname in sorted(set(tensors) - claimed[key]):
            if key == "gguf" and gname == "rope_freqs.weight":
                generated.append((gname, tensors[gname]))
            else:
                problems.append({"gguf": gname, "file": key, "problem": "no official source"})
    return pairs, generated, problems, {"official": official, **files}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path)
    parser.add_argument("--progress", type=Path, required=True, help="JSONL of per-tensor results")
    parser.add_argument("--budget-seconds", type=float, default=0, help="stop starting tensors after this")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--report", type=Path, help="write the summary when every tensor is done")
    parser.add_argument("--plan-only", action="store_true", help="map names and shapes, read no payload")
    args = parser.parse_args()

    t_start = time.monotonic()
    pairs, generated, problems, tables = build_pairs(args)
    config = json.loads((args.official / "config.json").read_text())
    done = {}
    if args.progress.exists():
        for line in args.progress.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["gguf"]] = r
    todo = [p for p in pairs if p[2] not in done]
    # Largest first, so the tail of a run is short tensors.
    todo.sort(key=lambda p: -p[1]["nbytes"])
    print(f"pairs {len(pairs)}, generated {len(generated)}, problems {len(problems)}, "
          f"done {len(done)}, to do {len(todo)}", file=sys.stderr)
    if args.plan_only:
        shape_bad = [p[0] for p in pairs if list(reversed(p[3]["dims"])) !=
                     official_shape_after_transform(p[0], p[1]["shape"])]
        print(json.dumps({"pairs": len(pairs), "generated": [g[0] for g in generated],
                          "problems": problems, "shape_mismatches": shape_bad}, indent=1))
        return 0

    lock = threading.Lock()
    stop = threading.Event()
    args.progress.parent.mkdir(parents=True, exist_ok=True)
    with args.progress.open("a", encoding="utf-8") as progress:
        def record(r: dict) -> None:
            with lock:
                progress.write(json.dumps(r, separators=(",", ":")) + "\n")
                progress.flush()
                done[r["gguf"]] = r

        for gname, dst in generated:
            if gname not in done:
                record(check_generated(gname, dst, config))

        def work(p):
            if stop.is_set():
                return None
            if args.budget_seconds and time.monotonic() - t_start > args.budget_seconds:
                stop.set()
                return None
            r = compare_pair(*p)
            record(r)
            return r

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for r in pool.map(work, todo):
                if r is not None and not r.get("equal", False):
                    print(f"DIFF {r['gguf']}: {r.get('payload') or r.get('mismatched_values')}",
                          file=sys.stderr)

    remaining = len([p for p in pairs if p[2] not in done])
    elapsed = time.monotonic() - t_start
    print(f"run {elapsed:.0f} s; remaining {remaining}", file=sys.stderr)
    if remaining or not args.report:
        return 0 if remaining == 0 else 3

    results = list(done.values())
    by_class = {}
    for r in results:
        c = by_class.setdefault(r["class"], {"tensors": 0, "shape_equal": 0, "payload_equal": 0,
                                             "bytes_read": 0, "methods": set()})
        c["tensors"] += 1
        c["shape_equal"] += bool(r.get("shape_equal"))
        c["payload_equal"] += bool(r.get("equal"))
        c["bytes_read"] += r.get("bytes_read", 0)
        c["methods"].add(r.get("method", "?"))
    for c in by_class.values():
        c["methods"] = sorted(c["methods"])
    census = {}
    for r in results:
        if "census" not in r:
            continue
        c = census.setdefault(r["class"], census_init())
        for k in ("values", "zero", "below_2m17", "to_zero", "above_65504", "inf_nan"):
            c[k] += r["census"][k]
        c["max_abs_bits"] = max(c["max_abs_bits"], r["census"]["max_abs_bits"])
    for c in census.values():
        c["max_abs"] = bf16_bits_to_float(c["max_abs_bits"])
        nonzero = c["values"] - c["zero"]
        c["share_below_2m17_of_nonzero"] = c["below_2m17"] / nonzero if nonzero else 0.0
        del c["max_abs_bits"]
    diffs = [r for r in results if not (r.get("equal") and r.get("shape_equal"))]
    report = {
        "schema": "gemma4.gguf-safetensors-compare.v1",
        "label": "byte-compared on CPU",
        "converter_rules": "llama.cpp 05446fd8bd13905421743c10e7311f5915ca9501 conversion/gemma.py "
                           "(Gemma4Model, Gemma3Model.modify_tensors, Gemma4VisionAudioModel), "
                           "gguf-py/gguf/tensor_mapping.py",
        "inputs": {
            "official": str(args.official), "gguf": str(args.gguf),
            "mmproj": str(args.mmproj) if args.mmproj else None,
            "official_tensors": len(tables["official"]),
            "gguf_tensors": len(tables["gguf"]),
            "mmproj_tensors": len(tables.get("mmproj", {})),
        },
        "coverage": {
            "pairs": len(pairs), "generated": len(generated), "compared": len(results),
            "full": len(results) == len(pairs) + len(generated),
            "bytes_read": sum(r.get("bytes_read", 0) for r in results),
        },
        "mapping_problems": problems,
        "by_class": by_class,
        "differences": diffs,
        "census_binary16": census,
        "result": "identical" if not diffs and not problems else "differences",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"report: {report['result']}, {len(results)} tensors", file=sys.stderr)
    return 0 if report["result"] == "identical" else 1


if __name__ == "__main__":
    raise SystemExit(main())
