#!/usr/bin/env python3
"""f53place: routed-expert placement for remote expert boxes (f53q or f53s), ranked by real decode traffic.

Input (one TOML config): the model (GGUF shards, or a K3XS store with its .json index), one or more routing CSVs
(`layer,expert,decode_selections,prompt_selections`, as written by trace_hist_resync.py --csv), the size of the
serving host's expert bank, and a list of boxes, each with a byte budget, the server it runs (`server = "f53q"`, the
default, or "f53s") and optionally the type combinations it takes. Any number of boxes; nothing here assumes two.

Output (one directory):
  bank.set           the experts the host bank is predicted to hold ("layer expert"), for the coverage figures only
  <box>.set          the engine's LLAMA_EXPERT_STORE_REMOTE_SET file for the box ("layer expert")
  <box>.idx          the box's index, gid = layer * n_expert + expert: f53q "gid offset gate_type down_type",
                     f53s "gid offset" (f53s reads two columns and would misparse f53q's four)
  <box>.bin          (bundle command) the records, gate|up|down raw GGUF block bytes, in .idx order
  <box>.bin.sha256   (bundle command) sha256sum-format digest of <box>.bin
  plan.json          groups, slot counts, per-box totals and the coverage table

Bank model (the fork's expert store, llama-moe-cache.cpp): layers are grouped by record layout; each group gets the
share of the bank budget its experts' bytes are of all expert bytes (every routed expert layer the engine banks,
including layers no box can take and layers outside a `layers` subset), and holds n slots for the largest n with
pad(stride * (n + 1), align) <= share, stride = pad(record, align), align = 2 MiB with the THP bank. The bank is a
decaying LFU, so in steady state a group holds its n most selected experts; the prediction takes exactly those.

Box sets are disjoint. They are filled in two passes, each expert to the eligible box with room whose assigned
selections per budget byte are lowest (so load follows budget): first every expert outside the predicted bank,
hottest (decode selections per record byte) first; then, if `bank.overlap_mib` is set, up to that many bytes of the
bank's least selected experts, each group giving up its share of them (bytes in proportion to its share of the bank),
coldest first. That approximates what the memory valve releases when it shrinks the bank (it drops the least
recently used slots of each group down to a floor share); see overlap_tail. Records
are written in assignment order, so the hottest records come first and are the ones mlock covers if the limit is
short. Experts no box can take (budget, type combination, server) stay with the host's NVMe.

usage:
  f53place.py plan     CONFIG OUTDIR                      write the sets, indexes and plan.json
  f53place.py bundle   CONFIG OUTDIR BOX [--stdout] [--max-mbps N] [--require-direct]
                                                          write BOX's records in its .idx order (or to stdout), with
                                                          O_DIRECT reads where the filesystem allows (warns on stderr
                                                          when it cannot, or fails with --require-direct), and its digest
  f53place.py coverage CONFIG BANK_MIB...                  decode share of a bank of each size with no boxes
"""
import argparse
import csv
import hashlib
import json
import mmap
import os
import struct
import sys
import time
import tomllib

# ggml type id -> (bytes per 256-value block, bytes of per-row header)
TYPES = {
    10: (84, 0),     # Q2_K
    11: (110, 0),    # Q3_K
    12: (144, 0),    # Q4_K
    13: (176, 0),    # Q5_K
    14: (210, 0),    # Q6_K
    16: (66, 0),     # IQ2_XXS
    17: (74, 0),     # IQ2_XS
    18: (98, 0),     # IQ3_XXS
    21: (110, 0),    # IQ3_S
    22: (82, 0),     # IQ2_S
    23: (136, 0),    # IQ4_XS
    154: (100, 4),   # IQ3_KT (fp32 row scale)
    155: (128, 4),   # IQ4_KT (fp32 row scale)
}
# (gate/up type, down type) pairs f53q serves today (make_layout: K-quants 12|13 / 13|14, KT 154|155 / 154|155), the
# default for an f53q box with no `combos`
F53Q_COMBOS = [(12, 13), (12, 14), (13, 13), (13, 14), (154, 154), (154, 155), (155, 154), (155, 155)]
# f53s (f53s.cpp) serves GLM-5.3-Flash's regular expert layers bit-exact against CUDA: gate/up IQ2_XS, down IQ3_XXS,
# 4096x2048 / 2048x4096, records of 8,060,928 bytes, 288 experts, layers below 48. Its index is "gid offset".
F53S_COMBOS = [(17, 18)]
F53S_RECORD, F53S_NEXP, F53S_NLAYER = 8060928, 288, 48
SERVERS = {"f53q": F53Q_COMBOS, "f53s": F53S_COMBOS}
# GLM-5.3-Flash UD-Q2_K_XL's pairs (IQ2_XS/IQ3_XXS: 39 layers, IQ3_XXS/IQ4_XS: layer 11, IQ2_XS/IQ4_XS: layers 12 and
# 44). 17/18 is served today by f53s (a box with server = "f53s"); f53q serves none of them, and no server takes 18/23
# or 17/23 yet (they need IQ4_XS down kernels with digests proving them bit-identical to CUDA mmvq). An f53q box that
# lists them gets a plan that names every pair it lists that f53q does not serve.
F53Q_Q2_TARGET_COMBOS = [(17, 18), (18, 23), (17, 23)]
MIB = 1 << 20
GIB = 1 << 30
PARTS = ("gate", "up", "down")


def pad(x, a):
    return (x + a - 1) // a * a


# ---------------------------------------------------------------------------------------------------------- model

class Layer:
    """One routed-expert layer: per part (gate, up, down) the source file, expert 0's offset, the bytes between two
    experts and the bytes of one expert's slice. record = gate|up|down slices of one expert."""

    def __init__(self, layer, types, part_bytes, sources, n_expert, why=None):
        self.layer, self.types, self.part_bytes, self.n_expert = layer, types, part_bytes, n_expert
        self.sources = sources  # [(path, offset of expert 0, stride)] per part
        self.record = sum(part_bytes)
        self.why = why  # why no box can take the layer (None: placeable); it still counts in the bank model

    def combo(self):
        """(gate/up type, down type): f53q applies the gate type to the up part, so the loaders only build layers
        whose gate and up types agree"""
        return (self.types[0], self.types[2])

    def spans(self, x):
        """(path, offset, length) reads that make up expert x's record, in record order"""
        return [(p, off + x * st, n) for (p, off, st), n in zip(self.sources, self.part_bytes)]


def slice_bytes(ty, ne0, ne1):
    if ty not in TYPES:
        raise ValueError(f"ggml type {ty} has no block size here")
    blk, hdr = TYPES[ty]
    if ne0 % 256:
        raise ValueError(f"row of {ne0} values is not whole 256-value blocks")
    return (hdr + ne0 // 256 * blk) * ne1


def read_gguf_header(path):
    """GGUF v2/v3 header -> (kv scalars, {name: (dims, type, absolute offset)}). Arrays are skipped."""
    sc = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def u(fmt):
            n = struct.calcsize("<" + fmt)
            return struct.unpack("<" + fmt, f.read(n))[0]

        def s():
            return f.read(u("Q")).decode("utf-8", "replace")

        def val(t):
            if t == 8:
                return s()
            if t == 9:
                et, n = u("I"), u("Q")
                if et in sc:
                    f.seek(n * struct.calcsize(sc[et]), 1)
                else:
                    for _ in range(n):
                        val(et)
                return None
            return u(sc[t])

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, nt, nkv = u("I"), u("Q"), u("Q")
        if ver < 2:
            raise ValueError(f"{path}: GGUF version {ver} unsupported")
        kv = {}
        for _ in range(nkv):
            k = s()
            kv[k] = val(u("I"))
        tensors = {}
        for _ in range(nt):
            name = s()
            nd = u("I")
            dims = [u("Q") for _ in range(nd)]
            ty, off = u("I"), u("Q")
            tensors[name] = (dims, ty, off)
        align = kv.get("general.alignment") or 32
        base = pad(f.tell(), align)
    return kv, {k: (d, t, base + o) for k, (d, t, o) in tensors.items()}


def skip_layer(L, why, banked=True):
    tail = "it stays with the host" if banked else "it stays with the host and is left out of the bank model"
    sys.stderr.write(f"layer {L}: {why}; {tail}\n")


def mismatch(L, types):
    """the reason a layer whose gate and up types differ is not placed, or None"""
    if types[0] == types[1]:
        return None
    why = f"gate type {types[0]} != up type {types[1]}, which no box server takes (an .idx line has one gate/up type)"
    skip_layer(L, why)
    return why


def layers_from_gguf(paths):
    tensors = {}
    for p in paths:
        for name, (dims, ty, off) in read_gguf_header(p)[1].items():
            tensors[name] = (p, dims, ty, off)
    out = {}
    for name in tensors:
        if not (name.startswith("blk.") and name.endswith(".ffn_gate_exps.weight")):
            continue
        L = int(name.split(".")[1])
        parts = [tensors.get(f"blk.{L}.ffn_{p}_exps.weight") for p in PARTS]
        if any(t is None for t in parts):
            continue  # fused gate_up or a partial layer: not an f53q record
        ne = parts[0][1][2]
        if any(len(t[1]) != 3 or t[1][2] != ne for t in parts):
            raise ValueError(f"layer {L}: expert tensors disagree on the expert count")
        types = tuple(t[2] for t in parts)
        try:
            sizes = [slice_bytes(t[2], t[1][0], t[1][1]) for t in parts]
        except ValueError as e:
            skip_layer(L, str(e), banked=False)  # a layer this tool cannot size
            continue
        out[L] = Layer(L, types, sizes, [(t[0], t[3], n) for t, n in zip(parts, sizes)], ne, mismatch(L, types))
    return out


def layers_from_k3xs(path):
    """K3XS store: records gate|up|down are contiguous at base_offset + x * record_size."""
    with open(path + ".json") as f:
        d = json.load(f)
    out = {}
    for l in d["layers"]:
        sizes = [l[f"{p}_size"] for p in PARTS]
        types = tuple(l[p]["type"] for p in PARTS)
        if sum(sizes) != l["record_size"]:
            raise ValueError(f"layer {l['layer']}: part sizes do not add up to the record size")
        L, R, B = l["layer"], l["record_size"], l["base_offset"]
        out[L] = Layer(L, types, sizes, [(path, B, R), (path, B + sizes[0], R), (path, B + sizes[0] + sizes[1], R)],
                       l["n_expert"], mismatch(L, types))
    return out


def read_routing(paths, key):
    """sum of the CSVs: {(layer, expert): selections}; key 'decode' or 'decode+prompt'"""
    cnt = {}
    for p in paths:
        with open(p, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            v = int(row["decode_selections"]) + (int(row["prompt_selections"]) if key == "decode+prompt" else 0)
            k = (int(row["layer"]), int(row["expert"]))
            cnt[k] = cnt.get(k, 0) + v
    return cnt


# ----------------------------------------------------------------------------------------------------------- plan

def bank_slots(groups, bank_bytes, align):
    """the fork's per-group slot count: share by expert bytes, one extra slot, stride and total padded to align"""
    host = {g: len(ls) * ls[0].n_expert * ls[0].record for g, ls in groups.items()}
    total = sum(host.values())
    slots = {}
    for g, ls in groups.items():
        budget = int(bank_bytes * host[g] / total)
        stride = pad(ls[0].record, align)
        n_max = len(ls) * ls[0].n_expert
        n = 0
        while n < n_max and pad(stride * (n + 2), align) <= budget:
            n += 1
        slots[g] = n
    return slots


def group_layers(layers):
    groups = {}
    for L in sorted(layers):
        lay = layers[L]
        groups.setdefault((lay.types, tuple(lay.part_bytes)), []).append(lay)
    return groups


def predict_bank(layers, cnt, bank_bytes, align):
    """{(layer, expert)} the LFU bank holds in steady state, and the per-group slot counts"""
    groups = group_layers(layers)
    slots = bank_slots(groups, bank_bytes, align)
    bank = set()
    for g, ls in groups.items():
        keys = [(l.layer, x) for l in ls for x in range(l.n_expert)]
        keys.sort(key=lambda k: (-cnt.get(k, 0), k))
        bank.update(keys[:slots[g]])
    return bank, groups, slots


def overlap_tail(groups, bank, cnt, overlap_bytes):
    """the bank experts the boxes also hold, in the order to assign them. The engine's memory valve releases, group by
    group, each group's least recently used slots down to LLAMA_EXPERT_STORE_VALVE_FLOOR of its slots. This models
    that per group: each group gives up its least selected bank experts, its share of overlap_bytes being its share of
    the bank's record bytes. When overlap_mib is the valve's full release (the floor share of the bank), the count per
    group is what the valve frees; selection counts stand in for recency, so the members are an approximation.
    Across groups the list is interleaved by rank within the group, coldest first."""
    if overlap_bytes <= 0:
        return []
    group_of = {l.layer: g for g, ls in groups.items() for l in ls}
    per = {g: [] for g in groups}
    for k in bank:
        per[group_of[k[0]]].append(k)
    for ks in per.values():
        ks.sort(key=lambda k: (cnt.get(k, 0), k))
    total = sum(len(ks) * groups[g][0].record for g, ks in per.items()) or 1
    tail = []
    for g, ks in per.items():
        rec = groups[g][0].record
        n = min(len(ks), int(overlap_bytes * len(ks) * rec / total) // rec)
        tail += [((i + 1) / len(ks), k) for i, k in enumerate(ks[:n])]
    return [k for _, k in sorted(tail)]


def eligible(box, lay):
    """can the box's server compute this layer's records"""
    if lay.why is not None or lay.combo() not in box["combos"]:
        return False
    if box.get("server", "f53q") == "f53s":
        return lay.record == F53S_RECORD and lay.n_expert == F53S_NEXP and lay.layer < F53S_NLAYER
    return True


def assign(layers, cnt, bank, boxes, tail=()):
    """disjoint box sets: {box name: [(layer, expert), ...] in assignment order}, and the pass each came from. Pass 0:
    every expert outside the bank, hottest (selections per record byte) first; pass 1: `tail`, in its order."""
    def density(k):
        return cnt.get(k, 0) / layers[k[0]].record

    every = [(L, x) for L in sorted(layers) for x in range(layers[L].n_expert)]
    outside = sorted((k for k in every if k not in bank), key=lambda k: (-density(k), k))
    state = {b["name"]: {"used": 0, "load": [0, 0], "keys": [], "passes": []} for b in boxes}
    for pss, cand in enumerate((outside, tail)):
        for k in cand:
            lay = layers[k[0]]
            best = None
            for b in boxes:
                s = state[b["name"]]
                if not eligible(b, lay) or s["used"] + lay.record > b["budget"]:
                    continue
                key = (s["load"][pss] / b["budget"], s["used"] / b["budget"])
                if best is None or key < best[0]:
                    best = (key, b["name"])
            if best is None:
                continue
            s = state[best[1]]
            s["used"] += lay.record
            s["load"][pss] += cnt.get(k, 0)
            s["keys"].append(k)
            s["passes"].append(pss)
    return state


def coverage(cnt, layers, bank, sets):
    """share of decode selections (over `layers`, the bank model's layers) served by the bank, each box (only experts
    outside the bank go remote) and the host's NVMe"""
    total = sum(v for k, v in cnt.items() if k[0] in layers) or 1
    b = sum(cnt.get(k, 0) for k in bank)
    per = {n: sum(cnt.get(k, 0) for k in ks if k not in bank) for n, ks in sets.items()}
    return {"bank": b / total, "boxes": {n: v / total for n, v in per.items()}, "nvme": (total - b - sum(per.values())) / total}


def load_config(path):
    with open(path, "rb") as f:
        c = tomllib.load(f)
    base = os.path.dirname(os.path.abspath(path))
    rel = lambda p: p if os.path.isabs(p) else os.path.join(base, p)
    m = c["model"]
    if ("gguf" in m) == ("k3xs" in m):
        raise ValueError("model: give exactly one of gguf (shard list) or k3xs (store path)")
    every = layers_from_gguf([rel(p) for p in m["gguf"]]) if "gguf" in m else layers_from_k3xs(rel(m["k3xs"]))
    cnt = read_routing([rel(p) for p in m["routing"]], m.get("rank", "decode"))
    only = m.get("layers")
    routed = {k[0] for k in cnt}
    # the bank model takes every routed expert layer (the engine banks them all); placement only the chosen ones a
    # box could take
    banked = {L: l for L, l in every.items() if L in routed or (only and L in only)}
    layers = {L: l for L, l in banked.items() if l.why is None and (L in only if only else True)}
    bank = c["bank"]
    boxes = []
    for b in c.get("box", []):
        if not b.get("name") or "/" in b["name"] or b["name"] in ("bank", "plan"):
            raise ValueError(f"box name {b.get('name')!r} is not usable as a file name")
        budget = int(b["budget_gib"] * GIB) if "budget_gib" in b else int(b["budget_mib"] * MIB)
        server = b.get("server", "f53q")
        if server not in SERVERS:
            raise ValueError(f"box {b['name']}: server {server!r} is not one of {', '.join(SERVERS)}")
        combos = [tuple(x) for x in b.get("combos", SERVERS[server])]
        if server == "f53s" and not set(combos) <= set(F53S_COMBOS):
            raise ValueError(f"box {b['name']}: f53s serves only {F53S_COMBOS}, not {combos}")
        boxes.append({"name": b["name"], "budget": budget, "combos": combos, "server": server})
    if len({b["name"] for b in boxes}) != len(boxes):
        raise ValueError("box names must be unique")
    return {"layers": layers, "bank_layers": banked, "cnt": cnt, "bank_bytes": int(bank["mib"] * MIB),
            "align": int(bank.get("align_mib", 2) * MIB), "overlap": int(bank.get("overlap_mib", 0) * MIB),
            "boxes": boxes}


def make_plan(cfg):
    layers, cnt = cfg["layers"], cfg["cnt"]
    banked = cfg.get("bank_layers", layers)
    bank, groups, slots = predict_bank(banked, cnt, cfg["bank_bytes"], cfg["align"])
    tail = [k for k in overlap_tail(groups, bank, cnt, cfg["overlap"]) if k[0] in layers]
    state = assign(layers, cnt, bank, cfg["boxes"], tail)
    sets = {n: s["keys"] for n, s in state.items()}
    cov = coverage(cnt, banked, bank, sets)
    return bank, groups, slots, state, cov


def write_plan(cfg, outdir):
    layers, cnt = cfg["layers"], cfg["cnt"]
    bank, groups, slots, state, cov = make_plan(cfg)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "bank.set"), "w") as f:
        for k in sorted(bank):
            f.write(f"{k[0]} {k[1]}\n")
    boxes = {}
    for b in cfg["boxes"]:
        s = state[b["name"]]
        server = b.get("server", "f53q")
        off = 0
        with open(os.path.join(outdir, b["name"] + ".set"), "w") as fs, \
             open(os.path.join(outdir, b["name"] + ".idx"), "w") as fi:
            for L, x in s["keys"]:
                lay = layers[L]
                fs.write(f"{L} {x}\n")
                types = f" {lay.types[0]} {lay.types[2]}" if server == "f53q" else ""
                fi.write(f"{L * lay.n_expert + x} {off}{types}\n")
                off += lay.record
        placed = sorted({layers[L].combo() for L, _ in s["keys"]})
        boxes[b["name"]] = {"server": server, "budget_bytes": b["budget"], "records": len(s["keys"]), "bytes": off,
                            "unserved_combos": [list(c) for c in placed if c not in SERVERS[server]],
                            "outside_bank": s["passes"].count(0), "bank_overlap": s["passes"].count(1),
                            "decode_share": cov["boxes"][b["name"]]}
    banked = cfg.get("bank_layers", layers)
    total = sum(v for k, v in cnt.items() if k[0] in banked)
    down = {n: cov["nvme"] + v for n, v in cov["boxes"].items()}
    plan = {"bank_mib": cfg["bank_bytes"] / MIB, "overlap_mib": cfg["overlap"] / MIB,
            "decode_selections": total, "layers": sorted(layers), "bank_layers": sorted(banked),
            "groups": [{"layers": [l.layer for l in ls], "types": list(g[0]), "record_bytes": ls[0].record,
                        "slots": slots[g], "of": len(ls) * ls[0].n_expert} for g, ls in groups.items()],
            "boxes": boxes, "coverage": cov, "nvme_if_box_down": down}
    with open(os.path.join(outdir, "plan.json"), "w") as f:
        json.dump(plan, f, indent=1)
    return plan


# --------------------------------------------------------------------------------------------------------- bundle

class Reader:
    """pread through O_DIRECT where the filesystem allows it (no page cache on the source host), else buffered. Every
    fall back to buffered reads is reported on stderr; with require_direct it raises instead, so a bundle built on the
    serving host never pulls its source through the page cache unnoticed."""

    def __init__(self, require_direct=False):
        self.fds, self.buf, self.require_direct = {}, None, require_direct

    def buffered(self, path, why):
        if self.require_direct:
            raise OSError(f"{path}: {why}, and --require-direct forbids buffered reads")
        sys.stderr.write(f"warning: {path}: {why}; reading it through the page cache\n")
        return os.open(path, os.O_RDONLY)

    def fd(self, path):
        if path not in self.fds:
            try:
                self.fds[path] = (os.open(path, os.O_RDONLY | os.O_DIRECT), True)
            except (OSError, AttributeError) as e:
                self.fds[path] = (self.buffered(path, f"O_DIRECT open failed ({e})"), False)
        return self.fds[path]

    def read(self, path, off, n):
        fd, direct = self.fd(path)
        if direct:
            a = off & ~4095
            end = pad(off + n, 4096)
            if self.buf is None or len(self.buf) < end - a:
                if self.buf is not None:
                    self.buf.close()
                self.buf = mmap.mmap(-1, pad(end - a, MIB))
            try:
                with memoryview(self.buf) as m, m[:end - a] as v:  # released here, so the buffer can be closed later
                    got = os.preadv(fd, [v], a)
                if got >= off + n - a:
                    return bytes(self.buf[off - a:off - a + n])
                why = f"O_DIRECT read at {a} returned {got} of {off + n - a} bytes"
            except OSError as e:
                why = f"O_DIRECT read at {a} failed ({e})"
            os.close(fd)
            del self.fds[path]
            self.fds[path] = (self.buffered(path, why), False)
            fd = self.fds[path][0]
        b = os.pread(fd, n, off)
        if len(b) != n:
            raise OSError(f"{path}: short read at {off}")
        return b

    def close(self):
        for fd, _ in self.fds.values():
            os.close(fd)
        self.fds = {}
        if self.buf is not None:
            self.buf.close()
            self.buf = None


def read_idx(path):
    with open(path) as f:
        return [tuple(int(v) for v in line.split()) for line in f if line.strip()]


def bundle(cfg, outdir, box, to_stdout=False, max_mbps=0.0, require_direct=False):
    layers = cfg["layers"]
    ne = {l.n_expert for l in layers.values()}
    if len(ne) != 1:
        raise ValueError("layers disagree on the expert count")
    ne = ne.pop()
    spec = next((b for b in cfg["boxes"] if b["name"] == box), None)
    if spec is None:
        raise ValueError(f"box {box!r} is not in the config")
    cols = 4 if spec.get("server", "f53q") == "f53q" else 2
    idx = read_idx(os.path.join(outdir, box + ".idx"))
    pos = 0
    for line in idx:  # the whole index is checked before a byte is written
        if len(line) != cols:
            raise ValueError(f"{box}.idx: {line} has {len(line)} columns, {spec.get('server', 'f53q')} reads {cols}")
        gid, off = line[:2]
        lay = layers.get(gid // ne)
        if lay is None or off != pos or tuple(line[2:]) not in ((), lay.combo()) or not eligible(spec, lay):
            raise ValueError(f"{box}.idx: {line} does not match the model or the box (offset {off} vs {pos})")
        pos += lay.record
    rd = Reader(require_direct)
    h = hashlib.sha256()
    out = sys.stdout.buffer if to_stdout else open(os.path.join(outdir, box + ".bin"), "wb")
    pos, t0 = 0, time.monotonic()
    try:
        for line in idx:
            L, x = divmod(line[0], ne)
            spans = []
            for p, o, n in layers[L].spans(x):  # one read for parts that sit back to back (a K3XS record)
                if spans and spans[-1][0] == p and spans[-1][1] + spans[-1][2] == o:
                    spans[-1][2] += n
                else:
                    spans.append([p, o, n])
            rec = b"".join(rd.read(p, o, n) for p, o, n in spans)
            out.write(rec)
            h.update(rec)
            pos += len(rec)
            if max_mbps > 0:
                ahead = pos / (max_mbps * 1e6) - (time.monotonic() - t0)
                if ahead > 0:
                    time.sleep(ahead)
        out.flush()
    finally:
        if not to_stdout:
            out.close()
        rd.close()
    line = f"{h.hexdigest()}  {box}.bin\n"
    with open(os.path.join(outdir, box + ".bin.sha256"), "w") as f:
        f.write(line)
    sys.stderr.write(f"{box}: {len(idx)} records, {pos} bytes, {time.monotonic() - t0:.1f} s, sha256 {h.hexdigest()}\n")
    return h.hexdigest(), pos


# ----------------------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("config"); p.add_argument("outdir")
    p = sub.add_parser("bundle"); p.add_argument("config"); p.add_argument("outdir"); p.add_argument("box")
    p.add_argument("--stdout", action="store_true"); p.add_argument("--max-mbps", type=float, default=0.0)
    p.add_argument("--require-direct", action="store_true", help="fail instead of falling back to buffered reads")
    p = sub.add_parser("coverage"); p.add_argument("config"); p.add_argument("bank_mib", type=float, nargs="+")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "plan":
        plan = write_plan(cfg, a.outdir)
        c = plan["coverage"]
        print(f"bank {plan['bank_mib']:.0f} MiB: {100 * c['bank']:.2f} % of decode selections")
        for n, b in plan["boxes"].items():
            print(f"  {n}: {b['records']} records, {b['bytes'] / GIB:.2f} of {b['budget_bytes'] / GIB:.2f} GiB "
                  f"({b['outside_bank']} outside the bank, {b['bank_overlap']} bank overlap), "
                  f"{100 * b['decode_share']:.2f} %; NVMe {100 * plan['nvme_if_box_down'][n]:.2f} % if it is down")
        print(f"  NVMe: {100 * c['nvme']:.2f} %")
        for n, b in plan["boxes"].items():
            if b["unserved_combos"]:
                print(f"  {n}: {b['server']} does not serve {', '.join(f'{g}/{d}' for g, d in b['unserved_combos'])}; "
                      f"its bundle cannot be loaded by {b['server']}")
                for srv, served in SERVERS.items():
                    ok = [c for c in b["unserved_combos"] if tuple(c) in served]
                    if ok and srv != b["server"]:
                        print(f"    {srv} serves {', '.join(f'{g}/{d}' for g, d in ok)} today: a box with "
                              f'server = "{srv}" and combos = {json.dumps(ok)} takes them')
                none = [c for c in b["unserved_combos"] if not any(tuple(c) in v for v in SERVERS.values())]
                if none:
                    print(f"    no server takes {', '.join(f'{g}/{d}' for g, d in none)} yet")
    elif a.cmd == "bundle":
        bundle(cfg, a.outdir, a.box, a.stdout, a.max_mbps, a.require_direct)
    else:
        for mib in a.bank_mib:
            bank, _, slots = predict_bank(cfg["bank_layers"], cfg["cnt"], int(mib * MIB), cfg["align"])
            c = coverage(cfg["cnt"], cfg["bank_layers"], bank, {})
            print(f"bank {mib:.0f} MiB: slots {sorted(slots.values(), reverse=True)}, "
                  f"{100 * c['bank']:.2f} % of decode selections, NVMe {100 * c['nvme']:.2f} %")


if __name__ == "__main__":
    main()
