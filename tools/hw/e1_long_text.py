#!/usr/bin/env python3
"""Write MedGemma's frozen e1-long prompt as text for `medgemma_reference_probe --text`.

Local GPU-lane helper, dropped with the other local files before the branch
is offered. The probes take one user message; e1-long is the multi-turn
conversation of tests/fixtures/long_conversation.txt. This renders the frozen
case from tests/fixtures/medgemma-2-26b-a4b/eval_prompt_cases.json with
Google's chat_template.jinja exactly as tools/medgemma_prompt_cases.py does,
requires the rendering's SHA-256 to equal the frozen digest in
eval_prompt_renders.json (the digest medgemma.medgemma_prompts holds this
engine's own rendering to), and writes the rendering without its leading
`<bos>`: `--text` adds the BOS itself (tokenizer.ggml.add_bos_token is true
in every MedGemma file).

    python3 -I docs/medgemma-2-gpu-lane/e1_long_text.py \\
        --template OFFICIAL_DIR/chat_template.jinja --out e1-long.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/medgemma-2-26b-a4b"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "tools"))
    import medgemma_prompt_cases as cases_tool  # noqa: E402  (needs jinja2)
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    spec = json.loads((FIXTURES / "eval_prompt_cases.json").read_text(encoding="utf-8"))
    frozen = json.loads((FIXTURES / "eval_prompt_renders.json").read_text(encoding="utf-8"))
    source = args.template.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != frozen["template_sha256"]:
        raise SystemExit("template is not the one the frozen renders were made with")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    text = cases_tool.render(env.from_string(source), spec["cases"]["e1-long"], spec["tools"])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != frozen["cases"]["e1-long"]["rendered_sha256"]:
        raise SystemExit(f"rendering {digest} differs from the frozen e1-long digest")
    if not text.startswith("<bos>") or text.count("<bos>") != 1:
        raise SystemExit("expected exactly one leading <bos>")
    args.out.write_bytes(text[len("<bos>"):].encode("utf-8"))
    print(f"e1-long: rendering sha256 {digest} equals the frozen digest; "
          f"wrote {len(text) - len('<bos>')} bytes without <bos> to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
