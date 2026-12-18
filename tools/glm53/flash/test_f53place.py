#!/usr/bin/env python3
"""f53place offline tests: synthetic GGUF and K3XS models, no real model or trace needed.
usage: python3 tools/glm53/flash/test_f53place.py"""
import hashlib
import importlib.util
import json
import os
import random
import struct
import tempfile
import unittest
from pathlib import Path


def rd(p, mode="r"):
    with open(p, mode) as f:
        return f.read()


def wr(p, data):
    with open(p, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)

spec = importlib.util.spec_from_file_location("f53place", Path(__file__).with_name("f53place.py"))
fp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fp)

NE = 6  # experts per layer in the synthetic model
# layer -> (gate/up type, down type): a regular layer, the IQ3_XXS/IQ4_XS layer and an IQ2_XS/IQ4_XS layer
LAYERS = {3: (17, 18), 4: (17, 18), 5: (18, 23), 6: (17, 23)}


def gguf_bytes(tensors, data):
    """GGUF v3 with one kv and the given tensors [(name, dims, type)] whose data blobs follow at 32-byte alignment"""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2)
    out += s("general.alignment") + struct.pack("<II", 4, 32)
    out += s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("a") + s("b")  # a string array to skip
    off = 0
    offs = []
    for (name, dims, ty), blob in zip(tensors, data):
        offs.append(off)
        off = fp.pad(off + len(blob), 32)
    for (name, dims, ty), o in zip(tensors, offs):
        out += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", ty, o)
    out += b"\0" * (fp.pad(len(out), 32) - len(out))
    body = bytearray()
    for blob, o in zip(data, offs):
        body += b"\0" * (o - len(body)) + blob
    return out + bytes(body)


def make_model(d, rng):
    """two GGUF shards and a K3XS store of the same experts; returns the shard paths, store path and
    {(layer, expert): record bytes}"""
    shards = [[], []]
    records = {}
    parts = {}
    for i, (L, (gu, dn)) in enumerate(LAYERS.items()):
        dims = {"gate": [512, 3, NE], "up": [512, 3, NE], "down": [256, 6, NE]}
        tys = {"gate": gu, "up": gu, "down": dn}
        for p in fp.PARTS:
            n = fp.slice_bytes(tys[p], dims[p][0], dims[p][1])
            blob = rng.randbytes(n * NE)
            parts[(L, p)] = (n, blob)
            shards[i % 2].append(((f"blk.{L}.ffn_{p}_exps.weight", dims[p], tys[p]), blob))
        for x in range(NE):
            records[(L, x)] = b"".join(parts[(L, p)][1][x * parts[(L, p)][0]:(x + 1) * parts[(L, p)][0]] for p in fp.PARTS)
    # a dense tensor that must be ignored
    shards[0].append((("blk.0.ffn_gate.weight", [256, 2], 12), rng.randbytes(288)))
    paths = []
    for i, sh in enumerate(shards):
        p = os.path.join(d, f"m-0000{i + 1}-of-00002.gguf")
        wr(p, gguf_bytes([t for t, _ in sh], [b for _, b in sh]))
        paths.append(p)
    store = os.path.join(d, "m.k3xs")
    layers, base = [], 4096
    with open(store, "wb") as f:
        f.write(b"\0" * base)
        for L, (gu, dn) in LAYERS.items():
            sz = [parts[(L, p)][0] for p in fp.PARTS]
            layers.append({"layer": L, "n_expert": NE, "record_size": sum(sz), "base_offset": base,
                           "gate_size": sz[0], "up_size": sz[1], "down_size": sz[2],
                           "gate": {"type": gu}, "up": {"type": gu}, "down": {"type": dn}})
            for x in range(NE):
                f.write(records[(L, x)])
            base += sum(sz) * NE
    wr(store + ".json", json.dumps({"n_expert": NE, "layers": layers}))
    return paths, store, records


def write_routing(path, cnt):
    with open(path, "w") as f:
        f.write("layer,expert,decode_selections,prompt_selections\n")
        for (L, x), v in sorted(cnt.items()):
            f.write(f"{L},{x},{v},{1000 - v}\n")


class F53Place(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.rng = random.Random(7)
        self.shards, self.store, self.records = make_model(self.d, self.rng)
        self.cnt = {(L, x): self.rng.randrange(1, 900) for L in LAYERS for x in range(NE)}
        write_routing(os.path.join(self.d, "r.csv"), self.cnt)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, boxes, bank=0, overlap=0, source="gguf", extra=""):
        """boxes [(name, budget bytes, combos)], bank and overlap in bytes"""
        src = f'gguf = {json.dumps(self.shards)}' if source == "gguf" else f'k3xs = "{self.store}"'
        text = f'[model]\n{src}\nrouting = ["r.csv"]\n{extra}\n[bank]\nmib = {bank / fp.MIB}\nalign_mib = {4096 / fp.MIB}\n'
        text += f"overlap_mib = {overlap / fp.MIB}\n"
        for name, budget, combos in boxes:
            text += f'[[box]]\nname = "{name}"\nbudget_mib = {budget / fp.MIB}\n'
            if combos is not None:
                text += f"combos = {json.dumps([list(c) for c in combos])}\n"
        p = os.path.join(self.d, "c.toml")
        wr(p, text)
        return fp.load_config(p)

    def test_bank_slots_match_the_engine(self):
        # GLM-5.3-Flash UD-Q2_K_XL record sizes; the fork logs 8912 / 204 / 421 slots for a 78000 MiB bank, 2 MiB THP
        def lay(L, sizes):
            return fp.Layer(L, (0, 0, 0), sizes, [("", 0, 0)] * 3, 288)
        layers = {L: lay(L, [2424832, 2424832, 3211264]) for L in list(range(3, 11)) + list(range(13, 44))}
        layers[11] = lay(11, [3211264, 3211264, 4456448])
        layers[12] = lay(12, [2424832, 2424832, 4456448])
        layers[44] = lay(44, [2424832, 2424832, 4456448])
        slots = fp.bank_slots(fp.group_layers(layers), 78000 * fp.MIB, 2 * fp.MIB)
        self.assertEqual(sorted(slots.values()), [204, 421, 8912])

    def test_gguf_reader(self):
        layers = fp.layers_from_gguf(self.shards)
        self.assertEqual(sorted(layers), sorted(LAYERS))
        for L, (gu, dn) in LAYERS.items():
            self.assertEqual(layers[L].types, (gu, gu, dn))
            for x in range(NE):
                got = b"".join(rd(p, "rb")[o:o + n] for p, o, n in layers[L].spans(x))
                self.assertEqual(got, self.records[(L, x)])

    def test_plan_bundle_three_boxes(self):
        rec = {L: len(self.records[(L, 0)]) for L in LAYERS}
        boxes = [("box-a", 3 * rec[5], None), ("box-b", 4 * rec[3], None), ("box-c", 6 * rec[3], [(17, 18)])]
        cfg = self.config(boxes, bank=4 * rec[3] * 4)
        out = os.path.join(self.d, "out")
        plan = fp.write_plan(cfg, out)
        sets = {}
        for name, budget, combos in boxes:
            keys = [tuple(map(int, l.split())) for l in rd(os.path.join(out, name + ".set")).splitlines()]
            sets[name] = keys
            self.assertLessEqual(sum(rec[L] for L, _ in keys), budget)
            if combos:
                self.assertTrue(all(LAYERS[L] in combos for L, _ in keys))
            # .idx: gid offset gate_type down_type, records back to back in .set order
            off = 0
            for (L, x), line in zip(keys, rd(os.path.join(out, name + ".idx")).splitlines()):
                self.assertEqual(line.split(), [str(L * NE + x), str(off), str(LAYERS[L][0]), str(LAYERS[L][1])])
                off += rec[L]
            digest, n = fp.bundle(cfg, out, name)
            data = rd(os.path.join(out, name + ".bin"), "rb")
            self.assertEqual(data, b"".join(self.records[k] for k in keys))
            self.assertEqual(len(data), n)
            self.assertEqual(rd(os.path.join(out, name + ".bin.sha256")), f"{hashlib.sha256(data).hexdigest()}  {name}.bin\n")
        allk = [k for ks in sets.values() for k in ks]
        self.assertEqual(len(allk), len(set(allk)), "box sets must be disjoint")
        bank = {tuple(map(int, l.split())) for l in rd(os.path.join(out, "bank.set")).splitlines()}
        self.assertFalse(bank & set(allk), "no overlap was asked for")
        # hottest (selections per byte) first within each box
        for keys in sets.values():
            dens = [self.cnt[k] / rec[k[0]] for k in keys]
            self.assertEqual(dens, sorted(dens, reverse=True))
        # the shares add up and the bank share is the bank's selections
        c = plan["coverage"]
        self.assertAlmostEqual(c["bank"] + sum(c["boxes"].values()) + c["nvme"], 1.0)
        tot = sum(self.cnt.values())
        self.assertAlmostEqual(c["bank"], sum(self.cnt[k] for k in bank) / tot)

    def test_k3xs_and_gguf_give_the_same_bundle(self):
        rec3 = len(self.records[(3, 0)])
        boxes = [("a", 5 * rec3, None), ("b", 5 * rec3, None)]
        digests = []
        for source in ("gguf", "k3xs"):
            cfg = self.config(boxes, bank=3 * rec3 * 4, source=source)
            out = os.path.join(self.d, source)
            fp.write_plan(cfg, out)
            digests.append([fp.bundle(cfg, out, n)[0] for n, _, _ in boxes])
            digests.append([rd(os.path.join(out, n + ".idx")) for n, _, _ in boxes])
        self.assertEqual(digests[0], digests[2])
        self.assertEqual(digests[1], digests[3])

    def test_overlap_takes_the_coldest_bank_experts(self):
        rec3 = len(self.records[(3, 0)])
        cfg = self.config([("a", 100 * rec3, None)], bank=6 * rec3 * 4, overlap=2.5 * rec3)
        bank, _, _, state, _ = fp.make_plan(cfg)
        keys, passes = state["a"]["keys"], state["a"]["passes"]
        tail = [k for k, p in zip(keys, passes) if p == 1]
        self.assertTrue(tail and set(tail) <= bank)
        self.assertLessEqual(sum(cfg["layers"][L].record for L, _ in tail), 2.5 * rec3)
        dens = lambda k: self.cnt[k] / cfg["layers"][k[0]].record
        coldest = sorted(bank, key=lambda k: (dens(k), k))[:len(tail)]
        self.assertEqual(tail, coldest)
        self.assertEqual(passes, sorted(passes), "everything outside the bank comes before the overlap")
        self.assertEqual({k for k, p in zip(keys, passes) if p == 0}, set(self.cnt) - bank)

    def test_load_follows_budget(self):
        rng = random.Random(3)
        cnt = {(3, x): rng.randrange(100, 200) for x in range(2000)}
        lay = {3: fp.Layer(3, (17, 17, 18), [10, 10, 10], [("", 0, 0)] * 3, 2000)}
        boxes = [{"name": "big", "budget": 30000, "combos": fp.F53Q_COMBOS},
                 {"name": "small", "budget": 10000, "combos": fp.F53Q_COMBOS}]
        st = fp.assign(lay, cnt, set(), boxes, 0)
        self.assertEqual(len(st["big"]["keys"]) + len(st["small"]["keys"]), 1333)
        ratio = st["big"]["load"][0] / st["small"]["load"][0]
        self.assertAlmostEqual(ratio, 3.0, delta=0.15)

    def test_routed_layers_only_and_config_errors(self):
        cnt = {k: v for k, v in self.cnt.items() if k[0] != 6}
        write_routing(os.path.join(self.d, "r.csv"), cnt)
        cfg = self.config([("a", 1, None)])
        self.assertEqual(sorted(cfg["layers"]), [3, 4, 5])
        with self.assertRaises(ValueError):
            self.config([("a", 1, None), ("a", 1, None)])
        with self.assertRaises(ValueError):
            self.config([("bank", 1, None)])


if __name__ == "__main__":
    unittest.main()
