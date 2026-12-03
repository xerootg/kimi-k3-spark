#!/usr/bin/env python3
"""Cut f53q records (gate|up|down of one expert) out of the GLM-5.3-Flash UD-Q4_K_XL GGUF shards.
usage: extract_q4.py <tensors.jsonl> <gguf dir> <layer> <out.bin> <expert> [expert ...]
tensors.jsonl: one JSON object per tensor (name, dims, type, file, abs = absolute byte offset in its shard),
as written by gguf_local.py."""
import json, os, sys
tj, gdir, L, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
experts = [int(x) for x in sys.argv[5:]]
ts = {t["name"]: t for t in map(json.loads, open(tj))}
parts = [ts[f"blk.{L}.ffn_{p}_exps.weight"] for p in ("gate", "up", "down")]
BS = {12: (256, 144), 13: (256, 176), 14: (256, 210)}
per = []
for t in parts:
    ne0, ne1, ne2 = t["dims"]
    qk, bs = BS[t["type"]]
    per.append(ne0 // qk * bs * ne1)
with open(out, "wb") as o:
    for e in experts:
        for t, n in zip(parts, per):
            with open(os.path.join(gdir, t["file"]), "rb") as f:
                f.seek(t["abs"] + e * n)
                b = f.read(n)
                assert len(b) == n
                o.write(b)
print(out, "layer", L, "types", [t["type"] for t in parts], "record", sum(per), "experts", experts)
