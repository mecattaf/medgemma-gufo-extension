#!/usr/bin/env python3
"""Record a GGUF file's header (metadata and tensor table) as a JSON fixture.

Reads only the header: from a local file, or from an HTTP(S) URL with Range
requests that grow until the tensor table is complete, so no tensor data is
downloaded. Scalars and short arrays are kept verbatim; long arrays (the
tokenizer tables) and long strings (the chat template) are recorded by
length and SHA-256 of their encoded bytes, which is enough to compare two
files' tokenizers or templates without copying them. The `source` block
records where the header came from: repository, revision, path and resolve
URL (when given or derivable), file size and LFS SHA-256 (when given), and
the byte range and SHA-256 of the header itself.

    python3 tools/gguf_header_table.py FILE.gguf --out table.json
    python3 tools/gguf_header_table.py \
      https://huggingface.co/ORG/REPO/resolve/REVISION/FILE.gguf \
      --repo ORG/REPO --revision REVISION --lfs-sha256 SHA --out table.json

Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
from pathlib import Path

SCHEMA = "gemma4.gguf-header-table.v1"
# Arrays up to this many elements and strings up to this many bytes are
# stored verbatim; longer ones by length and digest.
MAX_ARRAY = 64
MAX_STRING = 512

VALUE_TYPES = {
    0: ("u8", "<B"), 1: ("i8", "<b"), 2: ("u16", "<H"), 3: ("i16", "<h"),
    4: ("u32", "<I"), 5: ("i32", "<i"), 6: ("f32", "<f"), 7: ("bool", "<?"),
    8: ("str", None), 9: ("array", None), 10: ("u64", "<Q"), 11: ("i64", "<q"),
    12: ("f64", "<d"),
}
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16",
    26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
}


class NeedMore(Exception):
    """The buffer ended inside the header."""


class Cursor:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.data):
            raise NeedMore()
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> bytes:
        return self.take(self.unpack("<Q"))


def read_value(cur: Cursor, vtype: int) -> dict:
    name, fmt = VALUE_TYPES[vtype]
    if vtype == 8:
        raw = cur.string()
        if len(raw) <= MAX_STRING:
            return {"type": "str", "value": raw.decode("utf-8")}
        return {"type": "str", "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()}
    if vtype == 9:
        etype = cur.unpack("<I")
        count = cur.unpack("<Q")
        start = cur.pos
        items = [read_value(cur, etype) for _ in range(count)]
        ename = VALUE_TYPES[etype][0]
        if count <= MAX_ARRAY and etype != 9:
            return {"type": "array", "element": ename,
                    "value": [item.get("value") for item in items]}
        # Digest of the encoded elements (string arrays: each u64 length
        # followed by its bytes), independent of the surrounding file.
        return {"type": "array", "element": ename, "count": count,
                "sha256": hashlib.sha256(cur.data[start:cur.pos]).hexdigest()}
    return {"type": name, "value": cur.unpack(fmt)}


def parse(data: bytes) -> dict:
    cur = Cursor(data)
    if cur.take(4) != b"GGUF":
        raise SystemExit("not a GGUF file")
    version = cur.unpack("<I")
    n_tensors = cur.unpack("<Q")
    n_kv = cur.unpack("<Q")
    metadata = {}
    for _ in range(n_kv):
        key = cur.string().decode("utf-8")
        metadata[key] = read_value(cur, cur.unpack("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = cur.string().decode("utf-8")
        dims = [cur.unpack("<Q") for _ in range(cur.unpack("<I"))]
        gtype = cur.unpack("<I")
        offset = cur.unpack("<Q")
        tensors.append([name, dims, GGML_TYPES.get(gtype, str(gtype)), offset])
    alignment = metadata.get("general.alignment", {}).get("value", 32)
    header_end = cur.pos
    data_start = (header_end + alignment - 1) // alignment * alignment
    return {"version": version, "alignment": alignment,
            "header_bytes": header_end, "data_start": data_start,
            "metadata": metadata, "tensors": tensors,
            "header_sha256": hashlib.sha256(data[:header_end]).hexdigest()}


def fetch(url: str, size: int) -> bytes:
    request = urllib.request.Request(
        url, headers={"Range": f"bytes=0-{size - 1}", "User-Agent": "gguf-header-table"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def read_header(source: str, first: int, limit: int) -> tuple[dict, int | None]:
    if not source.startswith(("http://", "https://")):
        path = Path(source)
        with path.open("rb") as handle:
            size = first
            while True:
                handle.seek(0)
                data = handle.read(size)
                try:
                    return parse(data), path.stat().st_size
                except NeedMore:
                    if size >= limit or len(data) < size:
                        raise SystemExit("header larger than the limit or file truncated")
                    size *= 2
    size = first
    while True:
        data = fetch(source, size)
        try:
            return parse(data), None
        except NeedMore:
            if size >= limit or len(data) < size:
                raise SystemExit("header larger than the limit or response truncated")
            size *= 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", help="GGUF path or URL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", help="Hugging Face repository id, for provenance")
    parser.add_argument("--revision", help="pinned revision, for provenance")
    parser.add_argument("--path", help="file path inside the repository")
    parser.add_argument("--lfs-sha256", help="SHA-256 of the whole file (HF tree API)")
    parser.add_argument("--file-bytes", type=int, help="size of the whole file")
    parser.add_argument("--first", type=int, default=8 << 20, help="first read in bytes")
    parser.add_argument("--limit", type=int, default=128 << 20, help="largest read in bytes")
    args = parser.parse_args()

    table, local_size = read_header(args.source, args.first, args.limit)
    file_bytes = args.file_bytes or local_size
    if file_bytes is not None:
        last = max((t[3] for t in table["tensors"]), default=0)
        if table["data_start"] + last > file_bytes:
            raise SystemExit("tensor offsets run past the stated file size")
    path = args.path or Path(args.source).name
    if args.source.startswith(("http://", "https://")):
        url = args.source
    elif args.repo and args.revision:
        url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}/{path}"
    else:
        url = None
    out = {
        "schema": SCHEMA,
        "source": {k: v for k, v in {
            "repo": args.repo, "revision": args.revision, "path": path, "url": url,
            "file_bytes": file_bytes, "lfs_sha256": args.lfs_sha256,
            "header_bytes": table["header_bytes"],
            # The bytes header_sha256 covers; a Range request for them
            # reproduces the digest.
            "header_range": f"bytes=0-{table['header_bytes'] - 1}",
            "header_sha256": table["header_sha256"],
        }.items() if v is not None},
        "gguf_version": table["version"],
        "alignment": table["alignment"],
        "data_start": table["data_start"],
        "metadata": table["metadata"],
        "tensors": table["tensors"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write("{\n")
        items = list(out.items())
        for i, (key, value) in enumerate(items):
            if key == "tensors":
                handle.write(f'"{key}": [\n')
                handle.write(",\n".join(json.dumps(t, separators=(",", ":")) for t in value))
                handle.write("\n]")
            elif key == "metadata":
                handle.write(f'"{key}": {{\n')
                handle.write(",\n".join(
                    f"{json.dumps(k)}: {json.dumps(v, separators=(',', ':'), ensure_ascii=False)}"
                    for k, v in value.items()))
                handle.write("\n}")
            else:
                handle.write(f"{json.dumps(key)}: {json.dumps(value)}")
            handle.write(",\n" if i + 1 < len(items) else "\n")
        handle.write("}\n")
    print(f"{args.out}: {len(table['tensors'])} tensors, {len(table['metadata'])} keys, "
          f"header {table['header_bytes']} bytes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
