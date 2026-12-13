#!/usr/bin/env python3
"""E3 smoke requests (eval/prompts.json) against a running `gufo serve llm`.

Hardware-run helper.
Standard library only. Greedy (temperature 0). Writes one JSON object per
request to OUT (JSON Lines) and prints a one-line summary per request.

    python3 -I serve_smoke.py --url http://127.0.0.1:18096 --prompts PROMPTS.json
        --ids s01-chat,s02-chat-system,... --image PNG --out OUT.jsonl

--image stands in for the card's chest X-ray (not acquired) in s09, s10 and
e2-cxr-70x3. The G6 checks recorded per request: the request completed
(HTTP 200), finish_reason, no raw control strings (<turn|>, <channel|>,
<|channel>) in the answer, thoughts present when thinking was asked for,
tool-call arguments parse as JSON, and for s07 that the answer parses as JSON.
"""
from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request

RAW = ("<turn|>", "<channel|>", "<|channel>", "<|turn>", "<eos>")


def post(url: str, body: dict, timeout: float = 1800.0) -> tuple[int, dict, float]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.load(resp), time.monotonic() - start
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")}, time.monotonic() - start


def stream(url: str, body: dict, timeout: float = 1800.0) -> dict:
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    pieces, reasoning, finish, usage, timings = [], [], None, None, None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                think = delta.get("reasoning_content") or ""
                if (text or think) and first is None:
                    first = time.monotonic() - start
                if text or think:
                    chunks += 1
                pieces.append(text)
                reasoning.append(think)
                finish = choice.get("finish_reason") or finish
    total = time.monotonic() - start
    return {"status": 200, "ttft_s": first, "total_s": total, "content_chunks": chunks,
            "message": {"content": "".join(pieces), "reasoning_content": "".join(reasoning)},
            "finish_reason": finish, "usage": usage, "timings": timings}


def checks(case: dict, msg: dict, finish: str | None) -> dict:
    content = msg.get("content") or ""
    out = {"finish_reason": finish,
           "stopped": finish in ("stop", "tool_calls"),
           "raw_control_in_content": [s for s in RAW if s in content]}
    if case.get("thinking"):
        out["has_reasoning"] = bool(msg.get("reasoning_content"))
    if case.get("tools") and not case.get("tool_result"):
        calls = msg.get("tool_calls") or []
        ok = []
        for call in calls:
            try:
                json.loads(call["function"]["arguments"])
                ok.append(call["function"]["name"])
            except Exception:  # noqa: BLE001
                ok.append(None)
        out["tool_calls_parsed"] = ok
    if case["id"] == "s07-json":
        try:
            json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
            out["json_parses"] = True
        except Exception:  # noqa: BLE001
            out["json_parses"] = False
    if case["id"] == "s11-stop":
        out["exact_ok"] = content.strip() == "OK"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="medgemma-2-26B-A4B-it-Q8_0")
    ap.add_argument("--max-tokens", type=int, default=1024)
    args = ap.parse_args()
    spec = json.load(open(args.prompts))
    cases = {c["id"]: c for c in spec["E3_smoke"] + spec["E2_image_parity"]}
    tools = spec["tools"]
    image_url = None
    if args.image:
        image_url = "data:image/png;base64," + base64.b64encode(open(args.image, "rb").read()).decode()
    tool_turn = None  # s05's assistant message, for s06
    with open(args.out, "a") as out:
        for cid in args.ids.split(","):
            case = cases[cid]
            body: dict = {"model": args.model, "temperature": 0,
                          "max_tokens": case.get("max_tokens", args.max_tokens)}
            messages: list[dict] = []
            if case.get("system"):
                messages.append({"role": "system", "content": case["system"]})
            if case.get("image"):
                parts = [{"type": "image_url", "image_url": {"url": image_url}}] * case.get("image_count", 1)
                messages.append({"role": "user", "content": parts + [{"type": "text", "text": case["user"]}]})
            elif case.get("turns"):
                messages.append({"role": "user", "content": case["turns"][0]})
            else:
                messages.append({"role": "user", "content": case["user"]})
            if case.get("thinking"):
                body["chat_template_kwargs"] = {"enable_thinking": True}
                body["max_tokens"] = max(body["max_tokens"], 4096)
            if case.get("reasoning_budget"):
                body["reasoning_budget_tokens"] = case["reasoning_budget"]
            if case.get("tools"):
                body["tools"] = [tools[t] for t in case["tools"]]
                body["tool_choice"] = "auto"
            if case.get("tool_result"):
                if tool_turn is None:
                    raise SystemExit("s06 needs s05's tool call first")
                messages.append(tool_turn)
                messages.append({"role": "tool", "tool_call_id": tool_turn["tool_calls"][0].get("id", "call_0"),
                                 "content": case["tool_result"]})
            record: dict = {"id": cid, "request_messages": len(messages)}
            if cid == "s12-long-output":
                body["messages"] = messages
                r = stream(args.url, body)
                record.update(r)
                msg, finish = r["message"], r["finish_reason"]
            else:
                body["messages"] = messages
                status, resp, secs = post(args.url, body)
                record.update({"status": status, "seconds": secs})
                if status != 200:
                    record["error"] = resp
                    out.write(json.dumps(record) + "\n")
                    print(f"{cid}: HTTP {status}", flush=True)
                    continue
                choice = resp["choices"][0]
                msg, finish = choice["message"], choice.get("finish_reason")
                record.update({"message": msg, "finish_reason": finish, "usage": resp.get("usage"),
                               "timings": resp.get("timings")})
                if case.get("turns"):
                    messages.append({"role": "assistant", "content": msg.get("content") or ""})
                    messages.append({"role": "user", "content": case["turns"][1]})
                    body["messages"] = messages
                    status2, resp2, secs2 = post(args.url, body)
                    record["turn2"] = {"status": status2, "seconds": secs2,
                                       "message": resp2.get("choices", [{}])[0].get("message"),
                                       "finish_reason": resp2.get("choices", [{}])[0].get("finish_reason"),
                                       "usage": resp2.get("usage")}
                    if status2 == 200:
                        msg, finish = record["turn2"]["message"], record["turn2"]["finish_reason"]
                if case.get("tools") and not case.get("tool_result") and msg.get("tool_calls"):
                    tool_turn = {"role": "assistant", "content": msg.get("content") or "",
                                 "tool_calls": msg["tool_calls"]}
            record["checks"] = checks(case, msg, finish)
            out.write(json.dumps(record) + "\n")
            out.flush()
            c = (msg.get("content") or "").replace("\n", " ")
            print(f"{cid}: finish={finish} checks={json.dumps(record['checks'])} answer={c[:160]!r}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
