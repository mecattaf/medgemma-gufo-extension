#!/usr/bin/env python3
"""Check that another Gemma 4 chat template renders like the qualified one.

Renders every case of tests/fixtures/template_cases.json with the given Jinja
source, exactly as tools/template_goldens.py renders the goldens (sandboxed
Jinja2, trim_blocks and lstrip_blocks, tool-call arguments as mappings), and
compares each rendering's SHA-256 with the "gemma4" goldens in
tests/fixtures/chat_template_hf_goldens.json. Exit status 0 means every case
renders byte for byte as the qualified template does.

The template comes from a .jinja file, a local GGUF, or a GGUF URL (read with
HTTP Range requests, header only):

    python3 tools/template_compare.py --template chat_template.jinja
    python3 tools/template_compare.py --template model.gguf
    python3 tools/template_compare.py --template https://huggingface.co/ORG/REPO/resolve/REV/model.gguf
    python3 tools/template_compare.py --template T.jinja --json report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests/fixtures/template_cases.json"
GOLDENS = ROOT / "tests/fixtures/chat_template_hf_goldens.json"


def gguf_template(data: bytes) -> str | None:
    """tokenizer.chat_template from GGUF header bytes, or None if they end first."""
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise EOFError
        out = data[pos:pos + n]
        pos += n
        return out

    def u32() -> int:
        return struct.unpack("<I", take(4))[0]

    def u64() -> int:
        return struct.unpack("<Q", take(8))[0]

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(tag: int) -> None:
        if tag == 8:
            take(u64())
        elif tag == 9:
            element, count = u32(), u64()
            if element in sizes:
                take(sizes[element] * count)
            else:
                for _ in range(count):
                    skip(element)
        else:
            take(sizes[tag])

    try:
        if take(4) != b"GGUF":
            raise SystemExit("not a GGUF file")
        u32()
        u64()
        for _ in range(u64()):
            key = take(u64()).decode("utf-8")
            tag = u32()
            if key == "tokenizer.chat_template" and tag == 8:
                return take(u64()).decode("utf-8")
            skip(tag)
    except EOFError:
        return None
    raise SystemExit("GGUF has no tokenizer.chat_template")


def load_template(source: str) -> str:
    if source.startswith(("http://", "https://")):
        size = 8 << 20
        while size <= 128 << 20:
            request = urllib.request.Request(
                source, headers={"Range": f"bytes=0-{size - 1}", "User-Agent": "template-compare"})
            with urllib.request.urlopen(request, timeout=300) as response:
                text = gguf_template(response.read())
            if text is not None:
                return text
            size *= 2
        raise SystemExit("chat template lies past the read limit")
    path = Path(source)
    if path.suffix == ".gguf":
        with path.open("rb") as handle:
            text = gguf_template(handle.read(128 << 20))
        if text is None:
            raise SystemExit("chat template lies past the read limit")
        return text
    return path.read_text(encoding="utf-8")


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
    parser.add_argument("--template", required=True, help=".jinja file, GGUF file or GGUF URL")
    parser.add_argument("--json", type=Path, help="write a report here")
    args = parser.parse_args()

    source = load_template(args.template)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    template = env.from_string(source)
    spec = json.loads(CASES.read_text(encoding="utf-8"))
    goldens = json.loads(GOLDENS.read_text(encoding="utf-8"))["gemma4"]
    tools = spec["tools"]

    report = {
        "template": args.template,
        "template_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "template_bytes": len(source.encode("utf-8")),
        "golden_template_sha256": goldens["template_sha256"],
        "renderer": "jinja2 " + __import__("jinja2").__version__ + " sandboxed, trim_blocks, lstrip_blocks",
        "cases": {},
    }
    mismatches = 0
    for name, case in spec["cases"].items():
        want = goldens["cases"].get(name)
        try:
            text = render(template, case, tools).encode("utf-8")
            got = {"rendered_sha256": hashlib.sha256(text).hexdigest(), "rendered_bytes": len(text)}
        except Exception as error:  # noqa: BLE001 - a raising template is a result
            got = {"error": f"{type(error).__name__}: {error}"}
        same = want is not None and got.get("rendered_sha256") == want["rendered_sha256"]
        mismatches += 0 if same else 1
        report["cases"][name] = {**got, "matches_golden": same}
        print(f"{'same' if same else 'DIFF'}  {name}")
    report["matching"] = len(spec["cases"]) - mismatches
    report["total"] = len(spec["cases"])
    print(f"{report['matching']} of {report['total']} cases render as the goldens")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
