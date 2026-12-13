#!/usr/bin/env python3
"""Render MedGemma 2's frozen eval prompts with a Jinja chat template.

Turns docs/models/medgemma-2-26b-a4b/eval/prompts.json (E1, E2, E3) into
template cases in the schema of tests/fixtures/template_cases.json, renders
each with the given chat template exactly as tools/template_goldens.py
renders the goldens (sandboxed Jinja2, trim_blocks, lstrip_blocks, tool-call
arguments as mappings, bos_token "<bos>"), and writes:

- tests/fixtures/medgemma-2-26b-a4b/eval_prompt_cases.json: the cases;
- tests/fixtures/medgemma-2-26b-a4b/eval_prompt_renders.json: SHA-256 and
  length of each rendering, and the template's SHA-256.

`medgemma.medgemma_prompts` renders the same cases with this engine's
ChatTemplate and compares. Only digests of the renderings are stored.

Two prompts depend on the model's own output, which does not exist before a
run: s06 (the tool result) uses a representative call, and s08 (two turns)
renders its first turn only.

    python3 -I tools/medgemma_prompt_cases.py --template chat_template.jinja
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "docs/models/medgemma-2-26b-a4b/eval/prompts.json"
CONVERSATION = ROOT / "tests/fixtures/long_conversation.txt"
OUT = ROOT / "tests/fixtures/medgemma-2-26b-a4b"
IMAGE = {"type": "image_url", "image_url": {"url": "data:,"}}
S06_CALL = {"id": "call_1", "name": "search_fhir",
            "arguments": {"resource_type": "Observation", "patient": "123",
                          "code": "4548-4", "sort": "-date"}}


def conversation() -> list[dict]:
    """tests/target_test.cpp ConversationTokens: "@@ user" / "@@ model" turns."""
    raw = CONVERSATION.read_text(encoding="utf-8")
    lines = raw.split("\n")
    if raw.endswith("\n"):
        lines.pop()  # std::getline yields no empty last line
    messages, text, role, open_ = [], "", "user", False
    for line in lines:
        if line in ("@@ user", "@@ model"):
            if open_:
                messages.append({"role": role, "content": text.rstrip("\n")})
            text, open_ = "", True
            role = "user" if line == "@@ user" else "assistant"
        else:
            text += line + "\n"
    if open_:
        messages.append({"role": role, "content": text.rstrip("\n")})
    return messages


def user(entry: dict) -> list[dict]:
    out = []
    if "system" in entry:
        out.append({"role": "system", "content": entry["system"]})
    if "image" in entry:
        parts = [IMAGE] * entry.get("image_count", 1) + [{"type": "text", "text": entry["user"]}]
        out.append({"role": "user", "content": parts})
    else:
        out.append({"role": "user", "content": entry["turns"][0] if "turns" in entry else entry["user"]})
    return out


def cases(prompts: dict) -> dict:
    out = {}
    for e in prompts["E1_text_parity"]:
        out[e["id"]] = {"messages": conversation()} if e["id"] == "e1-long" else {"messages": user(e)}
    for e in prompts["E2_image_parity"]:
        out[e["id"]] = {"messages": user(e)}
    for e in prompts["E3_smoke"]:
        c: dict = {}
        if e.get("thinking"):
            c["enable_thinking"] = True
        if "tools" in e:
            c["tools"] = e["tools"]
        c["messages"] = user(e)
        if "tool_result" in e:
            c["messages"] += [
                {"role": "assistant", "content": "", "tool_calls": [S06_CALL]},
                {"role": "tool", "tool_call_id": S06_CALL["id"], "content": e["tool_result"]},
            ]
        out[e["id"]] = c
    return out


def openai_messages(messages: list[dict]) -> list[dict]:
    out = []
    for message in messages:
        converted = {key: value for key, value in message.items() if key != "tool_calls"}
        if "tool_calls" in message:
            converted["tool_calls"] = [
                {"id": call["id"], "type": "function",
                 "function": {"name": call["name"], "arguments": call["arguments"]}}
                for call in message["tool_calls"]
            ]
        out.append(converted)
    return out


def render(template, case: dict, tools: dict) -> str:
    return template.render(
        messages=openai_messages(case["messages"]),
        tools=[tools[name] for name in case.get("tools", [])] or None,
        add_generation_prompt=case.get("add_generation_prompt", True),
        enable_thinking=case.get("enable_thinking", False),
        preserve_thinking=case.get("preserve_thinking", False),
        bos_token="<bos>",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, required=True, help="chat_template.jinja")
    parser.add_argument("--source", default="google/medgemma-2-26B-A4B-it@7b3cfd24a9016d61812993108993b225c840f38e chat_template.jinja")
    args = parser.parse_args()

    prompts_raw = PROMPTS.read_bytes()
    prompts = json.loads(prompts_raw)
    spec = {"schema": "gemma4.medgemma-eval-prompt-cases.v1",
            "source": {"prompts": str(PROMPTS.relative_to(ROOT)),
                       "prompts_sha256": hashlib.sha256(prompts_raw).hexdigest(),
                       "conversation_sha256": hashlib.sha256(CONVERSATION.read_bytes()).hexdigest()},
            "note": "s06 uses a representative tool call; s08 renders its first turn only.",
            "tools": prompts["tools"], "cases": cases(prompts)}
    source = args.template.read_text(encoding="utf-8")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    template = env.from_string(source)
    renders = {}
    for name, case in spec["cases"].items():
        text = render(template, case, spec["tools"]).encode("utf-8")
        renders[name] = {"rendered_sha256": hashlib.sha256(text).hexdigest(),
                         "rendered_bytes": len(text)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval_prompt_cases.json").write_text(
        json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "eval_prompt_renders.json").write_text(json.dumps({
        "schema": "gemma4.medgemma-eval-prompt-renders.v1",
        "source": args.source,
        "template_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "renderer": f"jinja2 {jinja2.__version__} sandboxed, trim_blocks, lstrip_blocks",
        "cases": renders}, indent=1) + "\n", encoding="utf-8")
    print(f"{len(renders)} cases rendered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
