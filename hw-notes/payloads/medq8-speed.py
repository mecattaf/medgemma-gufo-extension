#!/usr/bin/env python3
"""medgemma-q8 speed requests (0.1.0's text and image speed requests), N repeats each, against a running server.

usage: medq8-speed.py URL IMAGE TOOLS_DIR N [MODEL_ID]   (TOOLS_DIR holds serve_smoke.py)
Prints one JSON object: per case the runs, the median decode tokens/s (after the first token), the median time to
first token and the prefill rate (prompt tokens / time to first token). With the continuation cache off a repeated
identical prompt can still be cheaper than the first; ttft and prefill figures are therefore given per run and the
first run is named.
"""
import base64, json, statistics, sys

url, img, tools, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
model = sys.argv[5] if len(sys.argv) > 5 else "medgemma"
sys.path.insert(0, tools)
import serve_smoke  # noqa: E402

data = "data:image/png;base64," + base64.b64encode(open(img, "rb").read()).decode()
cases = {
    "text": [{"role": "user", "content": "List five common causes of chest pain, one line each."}],
    "image": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data}},
                                            {"type": "text", "text": "What anatomical structures are visible here? Answer in a short list."}]}],
}
out = {"model": model, "repeats": n}
for name, messages in cases.items():
    runs = []
    for i in range(n):
        r = serve_smoke.stream(url, {"model": model, "temperature": 0, "max_tokens": 128, "messages": messages})
        usage = r.get("usage") or {}
        ttft = r["ttft_s"]
        dec = max((r["total_s"] or 0) - (ttft or 0), 1e-9)
        toks = usage.get("completion_tokens") or r["content_chunks"]
        prompt = usage.get("prompt_tokens")
        runs.append({"run": i + 1, "ttft_s": ttft, "total_s": r["total_s"], "completion_tokens": toks,
                     "prompt_tokens": prompt,
                     "decode_tok_per_s": (toks - 1) / dec if toks else None,
                     "prefill_tok_per_s": (prompt / ttft) if (prompt and ttft) else None,
                     "usage": usage, "server_timings": r.get("timings"), "finish_reason": r["finish_reason"],
                     "answer_head": (r["message"]["content"] or "")[:200]})
    def med(key):
        v = [x[key] for x in runs if x[key] is not None]
        return statistics.median(v) if v else None
    out[name] = {"runs": runs, "median_decode_tok_per_s": med("decode_tok_per_s"),
                 "median_ttft_s": med("ttft_s"), "median_prefill_tok_per_s": med("prefill_tok_per_s"),
                 "first_run_ttft_s": runs[0]["ttft_s"], "first_run_prefill_tok_per_s": runs[0]["prefill_tok_per_s"]}
json.dump(out, sys.stdout, indent=1)
