#!/usr/bin/env python3
"""f53q ownership for GLM-5.3-Flash UD-Q4_K_XL: the box gets experts [x0, x1) of every expert layer of the K3XS store.
Writes <name>.set (engine: "layer expert"), <name>.idx (f53q: "gid offset gate_type down_type" into <name>.bin) and
<name>.dd (shell lines that stream the records in that order with O_DIRECT). The Q2 version is mkown.py in
docs/evidence/glm-windows-2026-10-30/nuc-batched/; here the record size depends on the layer's types:
  Q4_K/Q4_K/Q5_K 15,204,352 B, Q5_K/Q5_K/Q6_K 18,415,616 B, Q4_K/Q4_K/Q6_K 16,318,464 B.
usage: mkown_q4.py <store.k3xs> <name> <x0> <x1>   (reads <store.k3xs>.json)"""
import json
import sys

BLOCK = {12: 144, 13: 176, 14: 210}           # ggml Q4_K, Q5_K, Q6_K: bytes per 256 values
COMBOS = {(12, 12, 13), (13, 13, 14), (12, 12, 14)}  # gate, up, down types f53q serves


def record_size(l):
    g, u, d = l["gate"], l["up"], l["down"]
    size = 0
    for t in (g, u, d):
        ne0, ne1 = t["dims"][0], t["dims"][1]
        size += ne0 // 256 * BLOCK[t["type"]] * ne1
    return size


def main():
    store, name, x0, x1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    d = json.load(open(store + ".json"))
    ne = d["n_expert"]
    off, n, skipped = 0, 0, []
    with open(name + ".set", "w") as fs, open(name + ".idx", "w") as fi, open(name + ".dd", "w") as fd:
        for l in d["layers"]:
            types = (l["gate"]["type"], l["up"]["type"], l["down"]["type"])
            if types not in COMBOS or l["gate"]["dims"][:2] != [4096, 2048] or l["down"]["dims"][:2] != [2048, 4096]:
                skipped.append(l["layer"])
                continue
            L, R, B = l["layer"], l["record_size"], l["base_offset"]
            assert R == record_size(l), (L, R, record_size(l))
            for x in range(x0, x1):
                fs.write(f"{L} {x}\n")
                fi.write(f"{L * ne + x} {off} {types[0]} {types[2]}\n")
                off += R
                n += 1
            fd.write(f"dd if={store} iflag=direct,skip_bytes bs={R} skip={B + x0 * R} count={x1 - x0} status=none\n")
    print(name, "records", n, "bytes", off, "layers skipped", skipped)


if __name__ == "__main__":
    main()
