#!/usr/bin/env python3
"""Check a MedGemma 2 GGUF pair against Google's official files (EVAL.md G2b).

Reads the official config.json, generation_config.json, processor_config.json,
tokenizer.json and chat_template.jinja from a directory, and the text GGUF and
vision sidecar headers from local files, then reports:

- config: every architecture value the converter writes (layers, widths,
  heads, KV heads per layer, head sizes, sliding pattern and window, experts
  and top-k, vocabulary, rope, norms, softcap, context) against the GGUF
  keys, and the vision tower's against the sidecar's;
- tokenizer: the GGUF token strings and merges against tokenizer.json, entry
  by entry; token-type counts; BOS/EOS/PAD/UNK/MASK ids against the configs;
- tokenizer goldens: the official tokenizer.json, run by Hugging Face
  `tokenizers` if installed, on tests/fixtures/tokenizer_goldens.json, against
  the llama.cpp ids this engine's tokenizer is tested on;
- chat template: SHA-256 of the official file and of the GGUF's embedded
  template against the template this engine qualifies.

From the gated files it writes only configuration values and special-token
strings that also appear in the public GGUF files, plus digests, counts and
equalities; no other content of those files.

    python3 -I tools/medgemma_official_check.py --official DIR \\
      --gguf MODEL.gguf --mmproj MMPROJ.gguf --out report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDENS = ROOT / "tests/fixtures/tokenizer_goldens.json"
QUALIFIED = {
    "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4": "Google canonical Gemma 4 (qualified on this branch)",
    "845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b": "Unsloth Gemma 4 (qualified upstream)",
}
TOKEN_TYPES = {1: "normal", 2: "unknown", 3: "control", 4: "user_defined", 5: "unused", 6: "byte"}


class Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise EOFError
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def value(self, tag: int):
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
               10: "<Q", 11: "<q", 12: "<d"}
        if tag == 8:
            return self.take(self.u64()).decode("utf-8", "surrogateescape")
        if tag == 9:
            etype, count = self.u32(), self.u64()
            return [self.value(etype) for _ in range(count)]
        return struct.unpack(fmt[tag], self.take(struct.calcsize(fmt[tag])))[0]


def gguf_metadata(path: Path) -> tuple[dict, dict]:
    with path.open("rb") as handle:
        data = handle.read(64 << 20)
    r = Reader(data)
    if r.take(4) != b"GGUF":
        raise SystemExit(f"{path}: not GGUF")
    r.u32()
    n_tensors, n_kv = r.u64(), r.u64()
    meta = {}
    for _ in range(n_kv):
        key = r.take(r.u64()).decode()
        meta[key] = r.value(r.u32())
    tensors = {}
    for _ in range(n_tensors):
        name = r.take(r.u64()).decode()
        dims = [r.u64() for _ in range(r.u32())]
        r.u32()
        r.u64()
        tensors[name] = dims
    return meta, tensors


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def check(rows: list, what: str, official, gguf) -> None:
    rows.append({"check": what, "official": official, "gguf": gguf, "equal": official == gguf})


def config_checks(cfg: dict, gen: dict, proc: dict, meta: dict, vmeta: dict, tensors: dict) -> list:
    t = cfg["text_config"]
    v = cfg["vision_config"]
    a = "gemma4."
    rows: list = []
    swa = [x == "sliding_attention" for x in t["layer_types"]]
    check(rows, "num_hidden_layers / block_count", t["num_hidden_layers"], meta[a + "block_count"])
    check(rows, "hidden_size / embedding_length", t["hidden_size"], meta[a + "embedding_length"])
    check(rows, "intermediate_size / feed_forward_length", t["intermediate_size"], meta[a + "feed_forward_length"])
    check(rows, "num_attention_heads / attention.head_count", t["num_attention_heads"], meta[a + "attention.head_count"])
    check(rows, "KV heads per layer (num_key_value_heads, num_global_key_value_heads, layer_types) / attention.head_count_kv",
          [t["num_key_value_heads"] if s else t["num_global_key_value_heads"] for s in swa],
          meta[a + "attention.head_count_kv"])
    check(rows, "global_head_dim / attention.key_length", t["global_head_dim"], meta[a + "attention.key_length"])
    check(rows, "global_head_dim / attention.value_length", t["global_head_dim"], meta[a + "attention.value_length"])
    check(rows, "head_dim / attention.key_length_swa", t["head_dim"], meta[a + "attention.key_length_swa"])
    check(rows, "head_dim / attention.value_length_swa", t["head_dim"], meta[a + "attention.value_length_swa"])
    check(rows, "per_layer_config of full-attention layers agrees with global_head_dim and num_global_key_value_heads",
          sorted({(c["head_dim"], c["num_key_value_heads"]) for c in t.get("per_layer_config", {}).values()}),
          sorted({(meta[a + "attention.key_length"], kv) for kv, s in zip(meta[a + "attention.head_count_kv"], swa) if not s}))
    check(rows, "layer_types / attention.sliding_window_pattern", swa, meta[a + "attention.sliding_window_pattern"])
    check(rows, "sliding_window / attention.sliding_window", t["sliding_window"], meta[a + "attention.sliding_window"])
    check(rows, "num_experts / expert_count", t["num_experts"], meta[a + "expert_count"])
    check(rows, "top_k_experts / expert_used_count", t["top_k_experts"], meta[a + "expert_used_count"])
    check(rows, "moe_intermediate_size / expert_feed_forward_length", t["moe_intermediate_size"], meta[a + "expert_feed_forward_length"])
    check(rows, "vocab_size / tokenizer.ggml.tokens count", t["vocab_size"], len(meta["tokenizer.ggml.tokens"]))
    check(rows, "vocab_size / token_embd rows", t["vocab_size"], tensors["token_embd.weight"][1])
    check(rows, "tie_word_embeddings / no output.weight", t["tie_word_embeddings"], "output.weight" not in tensors)
    check(rows, "attention_k_eq_v / no attn_v on full-attention layers",
          t["attention_k_eq_v"],
          all((f"blk.{i}.attn_v.weight" in tensors) == s for i, s in enumerate(swa)))
    check(rows, "rms_norm_eps (as f32) / attention.layer_norm_rms_epsilon", f32(t["rms_norm_eps"]), meta[a + "attention.layer_norm_rms_epsilon"])
    check(rows, "final_logit_softcapping / final_logit_softcapping", f32(t["final_logit_softcapping"]), meta[a + "final_logit_softcapping"])
    check(rows, "rope full_attention rope_theta / rope.freq_base",
          f32(t["rope_parameters"]["full_attention"]["rope_theta"]), meta[a + "rope.freq_base"])
    check(rows, "rope sliding_attention rope_theta / rope.freq_base_swa",
          f32(t["rope_parameters"]["sliding_attention"]["rope_theta"]), meta[a + "rope.freq_base_swa"])
    check(rows, "global_head_dim / rope.dimension_count (converter: full head, proportional rope in rope_freqs)",
          t["global_head_dim"], meta[a + "rope.dimension_count"])
    check(rows, "head_dim x sliding partial_rotary_factor (default 1.0) / rope.dimension_count_swa",
          int(t["head_dim"] * t["rope_parameters"]["sliding_attention"].get("partial_rotary_factor", 1.0)),
          meta[a + "rope.dimension_count_swa"])
    check(rows, "max_position_embeddings / context_length", t["max_position_embeddings"], meta[a + "context_length"])
    check(rows, "num_kv_shared_layers / attention.shared_kv_layers", t["num_kv_shared_layers"], meta[a + "attention.shared_kv_layers"])
    check(rows, "hidden_size_per_layer_input / embedding_length_per_layer_input", t["hidden_size_per_layer_input"], meta[a + "embedding_length_per_layer_input"])
    check(rows, "bos_token_id / tokenizer.ggml.bos_token_id", t["bos_token_id"], meta["tokenizer.ggml.bos_token_id"])
    check(rows, "text eos_token_id / tokenizer.ggml.eos_token_id", t["eos_token_id"], meta["tokenizer.ggml.eos_token_id"])
    check(rows, "pad_token_id / tokenizer.ggml.padding_token_id", t["pad_token_id"], meta["tokenizer.ggml.padding_token_id"])
    check(rows, "generation top_k / general.sampling.top_k", gen["top_k"], meta["general.sampling.top_k"])
    check(rows, "generation top_p (as f32) / general.sampling.top_p", f32(gen["top_p"]), meta["general.sampling.top_p"])
    check(rows, "generation temperature / general.sampling.temp", f32(gen["temperature"]), meta["general.sampling.temp"])
    # Vision tower against the sidecar.
    c = "clip.vision."
    check(rows, "vision hidden_size / clip.vision.embedding_length", v["hidden_size"], vmeta[c + "embedding_length"])
    check(rows, "vision intermediate_size / clip.vision.feed_forward_length", v["intermediate_size"], vmeta[c + "feed_forward_length"])
    check(rows, "vision num_hidden_layers / clip.vision.block_count", v["num_hidden_layers"], vmeta[c + "block_count"])
    check(rows, "vision num_attention_heads / clip.vision.attention.head_count", v["num_attention_heads"], vmeta[c + "attention.head_count"])
    check(rows, "vision patch_size / clip.vision.patch_size", v["patch_size"], vmeta[c + "patch_size"])
    check(rows, "vision rms_norm_eps (as f32) / clip.vision.attention.layer_norm_epsilon", f32(v["rms_norm_eps"]), vmeta[c + "attention.layer_norm_epsilon"])
    check(rows, "text hidden_size / clip.vision.projection_dim", t["hidden_size"], vmeta[c + "projection_dim"])
    check(rows, "processor image_mean / clip.vision.image_mean", [f32(x) for x in proc["image_processor"]["image_mean"]], vmeta[c + "image_mean"])
    check(rows, "processor image_std / clip.vision.image_std", [f32(x) for x in proc["image_processor"]["image_std"]], vmeta[c + "image_std"])
    check(rows, "vision hidden_activation gelu_pytorch_tanh / clip.use_gelu", v["hidden_activation"] == "gelu_pytorch_tanh", vmeta["clip.use_gelu"])
    return rows


def tokenizer_checks(tok: dict, meta: dict) -> dict:
    vocab = tok["model"]["vocab"]
    by_id: dict[int, str] = {i: s for s, i in vocab.items()}
    for added in tok.get("added_tokens", []):
        by_id[added["id"]] = added["content"]
    n = max(by_id) + 1
    official_tokens = [by_id.get(i) for i in range(n)]
    gguf_tokens = meta["tokenizer.ggml.tokens"]
    token_diffs = [i for i in range(max(n, len(gguf_tokens)))
                   if i >= n or i >= len(gguf_tokens) or official_tokens[i] != gguf_tokens[i]]
    merges = tok["model"].get("merges", [])
    official_merges = [" ".join(m) if isinstance(m, list) else m for m in merges]
    gguf_merges = meta.get("tokenizer.ggml.merges", [])
    merge_diffs = [i for i in range(max(len(official_merges), len(gguf_merges)))
                   if i >= len(official_merges) or i >= len(gguf_merges) or official_merges[i] != gguf_merges[i]]
    types = meta["tokenizer.ggml.token_type"]
    type_counts = {}
    for x in types:
        type_counts[TOKEN_TYPES.get(x, str(x))] = type_counts.get(TOKEN_TYPES.get(x, str(x)), 0) + 1
    special_added = {a["id"]: a["content"] for a in tok.get("added_tokens", []) if a.get("special")}
    added_typed = {}
    for i in special_added:
        added_typed[TOKEN_TYPES.get(types[i], str(types[i]))] = added_typed.get(TOKEN_TYPES.get(types[i], str(types[i])), 0) + 1
    ids = {k: meta.get(f"tokenizer.ggml.{k}_token_id") for k in ("bos", "eos", "unknown", "padding", "mask")}
    return {
        "tokenizer_model": tok["model"]["type"],
        "official_entries": n,
        "gguf_tokens": len(gguf_tokens),
        "tokens_equal": not token_diffs,
        "token_differences": len(token_diffs),
        "first_token_differences": token_diffs[:10],
        "official_merges": len(official_merges),
        "gguf_merges": len(gguf_merges),
        "merges_equal": not merge_diffs,
        "merge_differences": len(merge_diffs),
        "gguf_token_types": type_counts,
        "special_added_tokens": len(special_added),
        "special_added_tokens_typed_in_gguf": added_typed,
        "special_ids": {k: {"id": v, "official_token": by_id.get(v), "gguf_token": gguf_tokens[v] if v is not None else None}
                        for k, v in ids.items()},
        "unk_token": tok["model"].get("unk_token"),
        "byte_fallback": tok["model"].get("byte_fallback"),
    }


def golden_checks(tokenizer_path: Path) -> dict:
    try:
        from tokenizers import Tokenizer  # type: ignore
        import tokenizers
    except ImportError:
        return {"run": False, "reason": "tokenizers is not installed"}
    goldens = json.loads(GOLDENS.read_text())
    tk = Tokenizer.from_file(str(tokenizer_path))
    rows = []
    for e in goldens["entries"]:
        raw = bytes.fromhex(e["text_hex"])
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            rows.append({"name": e["name"], "result": "not applicable: invalid UTF-8"})
            continue
        ids = tk.encode(text, add_special_tokens=False).ids
        if "llama_cpp_ids" in e:
            want = e["llama_cpp_ids"]
            same = ids == want
        else:
            blob = b"".join(struct.pack("<I", i) for i in ids)
            same = len(ids) == e["llama_cpp_count"] and hashlib.sha256(blob).hexdigest() == e["llama_cpp_ids_sha256"]
        rows.append({"name": e["name"], "result": "equal" if same else "differs", "ids": len(ids),
                     "recorded_hf": e.get("hf")})
    return {"run": True, "tokenizers": tokenizers.__version__,
            "goldens_tokenizer_sha256": goldens["hf_tokenizer"]["tokenizer_sha256"],
            "equal": sum(r["result"] == "equal" for r in rows),
            "differs": sum(r["result"] == "differs" for r in rows),
            "not_applicable": sum(r["result"].startswith("not applicable") for r in rows),
            "entries": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    files = {name: sha(args.official / name) for name in
             ("config.json", "generation_config.json", "processor_config.json",
              "tokenizer_config.json", "tokenizer.json", "chat_template.jinja")}
    cfg = json.loads((args.official / "config.json").read_text())
    gen = json.loads((args.official / "generation_config.json").read_text())
    proc = json.loads((args.official / "processor_config.json").read_text())
    tok = json.loads((args.official / "tokenizer.json").read_text())
    meta, tensors = gguf_metadata(args.gguf)
    vmeta, _ = gguf_metadata(args.mmproj)

    config_rows = config_checks(cfg, gen, proc, meta, vmeta, tensors)
    tokenizer = tokenizer_checks(tok, meta)
    goldens = golden_checks(args.official / "tokenizer.json")
    gguf_template = hashlib.sha256(meta["tokenizer.chat_template"].encode("utf-8", "surrogateescape")).hexdigest()
    template = {
        "official_sha256": files["chat_template.jinja"],
        "gguf_embedded_sha256": gguf_template,
        "equal": files["chat_template.jinja"] == gguf_template,
        "qualified_as": QUALIFIED.get(files["chat_template.jinja"], "not qualified"),
    }
    gen_eos = gen["eos_token_id"] if isinstance(gen["eos_token_id"], list) else [gen["eos_token_id"]]
    report = {
        "schema": "gemma4.medgemma-official-check.v1",
        "official_files_sha256": files,
        "config": {"checks": len(config_rows), "equal": sum(r["equal"] for r in config_rows),
                   "rows": config_rows},
        "generation_eos_ids": {str(i): meta["tokenizer.ggml.tokens"][i] for i in gen_eos},
        "tokenizer": tokenizer,
        "tokenizer_goldens": goldens,
        "chat_template": template,
    }
    report["result"] = "pass" if (report["config"]["equal"] == report["config"]["checks"]
                                  and tokenizer["tokens_equal"] and tokenizer["merges_equal"]
                                  and template["equal"]
                                  and (not goldens.get("run") or goldens["differs"] == 0)) else "fail"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{report['result']}: config {report['config']['equal']}/{report['config']['checks']}, "
          f"tokens {tokenizer['tokens_equal']}, merges {tokenizer['merges_equal']}, "
          f"template {template['equal']}, goldens {goldens.get('equal')}/{len(goldens.get('entries', []))}",
          file=sys.stderr)
    return 0 if report["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
