"""Download only the tensors a lens needs from Inkling 2 Mini's 19.5 GB weights file.

The model's weights are one safetensors file on the Hugging Face Hub. Its header lists every
tensor's byte range, so the unembedding (bf16, 926 MB), the final norm and the small mixing
queries can be fetched with HTTP range requests, without the experts. They are saved to
research/weights/inkling_head.safetensors (gitignored), under the checkpoint's own names.

Code on NDIF cannot read the weights; this copy is only for training and checking lenses here.

    .venv/bin/python research/fetch_weights.py
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = "thinkingmachines/Inkling-2-Mini"
REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"  # main on 2026-12-27
FILE = "model-00001-of-00001.safetensors"
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{FILE}"
OUT = Path(__file__).parent / "weights" / "inkling_head.safetensors"

WANTED_EXACT = {"model.llm.unembed.weight", "model.llm.norm.weight", "model.llm.attn_res.output_query"}
WANTED_PREFIXES = ("model.llm.attn_res.attn_queries.", "model.llm.attn_res.mlp_queries.")
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}


def fetch(start: int, end: int) -> bytes:
    """Bytes [start, end) of the file, by one range request (curl follows the Hub's redirect)."""
    with tempfile.NamedTemporaryFile() as tmp:
        subprocess.run(["curl", "-sSfL", "--retry", "3", "-r", f"{start}-{end - 1}", "-o", tmp.name, URL], check=True)
        data = Path(tmp.name).read_bytes()
    if len(data) != end - start:
        sys.exit(f"range {start}-{end}: got {len(data)} bytes, expected {end - start}")
    return data


def main() -> None:
    header_len = struct.unpack("<Q", fetch(0, 8))[0]
    header = json.loads(fetch(8, 8 + header_len))
    base = 8 + header_len
    names = sorted(k for k in header if k != "__metadata__" and (k in WANTED_EXACT or k.startswith(WANTED_PREFIXES)))
    missing = WANTED_EXACT - set(names)
    if missing:
        sys.exit(f"not in the file: {missing}")
    tensors = {}
    for name in names:
        entry = header[name]
        a, b = entry["data_offsets"]
        size_mb = (b - a) / 1e6
        if size_mb > 1:
            print(f"fetching {name} ({entry['dtype']}, {entry['shape']}, {size_mb:.0f} MB)...", flush=True)
        raw = bytearray(fetch(base + a, base + b))
        tensors[name] = torch.frombuffer(raw, dtype=DTYPES[entry["dtype"]]).reshape(entry["shape"]).clone()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(OUT), metadata={"repo": REPO, "revision": REVISION, "file": FILE})
    print(f"saved {len(tensors)} tensors to {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")
    u = tensors["model.llm.unembed.weight"]
    print(f"unembed {tuple(u.shape)} {u.dtype}, finite: {bool(torch.isfinite(u.float()).all())}, mean |w| {u.float().abs().mean():.4f}")


if __name__ == "__main__":
    main()
