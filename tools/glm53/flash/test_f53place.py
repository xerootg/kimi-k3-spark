#!/usr/bin/env python3
"""f53place offline tests: synthetic GGUF and K3XS models, no real model or trace needed.
usage: python3 tools/glm53/flash/test_f53place.py"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import random
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock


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

    def config(self, boxes, bank=0, overlap=0, source="gguf", extra="", servers=None):
        """boxes [(name, budget bytes, combos)], bank and overlap in bytes; combos None = the Q2 target pairs of the
        synthetic model, "default" = no combos key (what f53q serves today)"""
        src = f'gguf = {json.dumps(self.shards)}' if source == "gguf" else f'k3xs = "{self.store}"'
        text = f'[model]\n{src}\nrouting = ["r.csv"]\n{extra}\n[bank]\nmib = {bank / fp.MIB}\nalign_mib = {4096 / fp.MIB}\n'
        text += f"overlap_mib = {overlap / fp.MIB}\n"
        for name, budget, combos in boxes:
            text += f'[[box]]\nname = "{name}"\nbudget_mib = {budget / fp.MIB}\n'
            if servers and name in servers:
                text += f'server = "{servers[name]}"\n'
            if combos != "default":
                combos = fp.F53Q_Q2_TARGET_COMBOS if combos is None else combos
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

    def test_overlap_takes_each_groups_coldest_bank_experts(self):
        rec3 = len(self.records[(3, 0)])
        overlap = 6 * rec3
        cfg = self.config([("a", 100 * rec3, None)], bank=6 * rec3 * 4, overlap=overlap)
        bank, groups, _, state, _ = fp.make_plan(cfg)
        keys, passes = state["a"]["keys"], state["a"]["passes"]
        tail = [k for k, p in zip(keys, passes) if p == 1]
        self.assertTrue(tail and set(tail) <= bank)
        self.assertLessEqual(sum(cfg["layers"][L].record for L, _ in tail), overlap)
        self.assertEqual(passes, sorted(passes), "everything outside the bank comes before the overlap")
        self.assertEqual({k for k, p in zip(keys, passes) if p == 0}, set(self.cnt) - bank)
        # per group: its least selected bank experts (raw counts), as many as its share of the bank's record bytes buys
        gbank = {g: sorted((k for k in bank if k[0] in {l.layer for l in ls}), key=lambda k: (self.cnt[k], k))
                 for g, ls in groups.items()}
        total = sum(len(ks) * groups[g][0].record for g, ks in gbank.items())
        n_groups = 0
        for g, ks in gbank.items():
            rec = groups[g][0].record
            n = int(overlap * len(ks) * rec / total) // rec
            self.assertEqual([k for k in tail if k in set(ks)], ks[:n])
            n_groups += n > 0
        self.assertGreater(n_groups, 1, "the overlap must come from more than one group")
        # interleaved by rank within the group, coldest first
        rank = {k: (ks.index(k) + 1) / len(ks) for ks in gbank.values() for k in ks}
        self.assertEqual([rank[k] for k in tail], sorted(rank[k] for k in tail))

    def test_load_follows_budget(self):
        rng = random.Random(3)
        cnt = {(3, x): rng.randrange(100, 200) for x in range(2000)}
        lay = {3: fp.Layer(3, (17, 17, 18), [10, 10, 10], [("", 0, 0)] * 3, 2000)}
        boxes = [{"name": "big", "budget": 30000, "combos": fp.F53Q_Q2_TARGET_COMBOS},
                 {"name": "small", "budget": 10000, "combos": fp.F53Q_Q2_TARGET_COMBOS}]
        st = fp.assign(lay, cnt, set(), boxes)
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

    def test_default_combos_are_what_f53q_serves(self):
        k = {(g, d) for g in (12, 13) for d in (13, 14)}
        kt = {(g, d) for g in (154, 155) for d in (154, 155)}
        self.assertEqual(set(fp.F53Q_COMBOS), k | kt)
        self.assertFalse(set(fp.F53Q_Q2_TARGET_COMBOS) & set(fp.F53Q_COMBOS))
        # the synthetic model is all Q2 pairs: a box with the default combos takes nothing
        cfg = self.config([("a", 1 << 30, "default")])
        plan = fp.write_plan(cfg, os.path.join(self.d, "out"))
        self.assertEqual(plan["boxes"]["a"]["records"], 0)
        self.assertEqual(plan["boxes"]["a"]["unserved_combos"], [])
        # one that lists the target pairs gets a plan that names them as unserved
        cfg = self.config([("a", 1 << 30, None)])
        plan = fp.write_plan(cfg, os.path.join(self.d, "out2"))
        self.assertEqual(plan["boxes"]["a"]["records"], len(self.cnt))
        self.assertEqual(plan["boxes"]["a"]["unserved_combos"], sorted([list(c) for c in set(LAYERS.values())]))
        # a K-quant layer is placed with the defaults
        lay = {3: fp.Layer(3, (12, 12, 14), [10, 10, 10], [("", 0, 0)] * 3, 4)}
        st = fp.assign(lay, {(3, x): 1 for x in range(4)}, set(), [{"name": "a", "budget": 1000, "combos": fp.F53Q_COMBOS}])
        self.assertEqual(len(st["a"]["keys"]), 4)

    def test_gate_up_type_mismatch_is_skipped(self):
        dims = {"gate": [512, 3, NE], "up": [512, 3, NE], "down": [256, 6, NE]}
        tys = {7: {"gate": 17, "up": 18, "down": 18}, 8: {"gate": 17, "up": 17, "down": 18}}
        tensors, blobs = [], []
        for L, t in tys.items():
            for p in fp.PARTS:
                tensors.append((f"blk.{L}.ffn_{p}_exps.weight", dims[p], t[p]))
                blobs.append(self.rng.randbytes(fp.slice_bytes(t[p], dims[p][0], dims[p][1]) * NE))
        path = os.path.join(self.d, "mix.gguf")
        wr(path, gguf_bytes(tensors, blobs))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            got = fp.layers_from_gguf([path])
        # layer 7 is kept for the bank model but no box can take it
        self.assertEqual(sorted(got), [7, 8])
        self.assertIsNotNone(got[7].why)
        self.assertIsNone(got[8].why)
        self.assertIn("layer 7: gate type 17 != up type 18", err.getvalue())
        box = {"name": "a", "budget": 1 << 40, "combos": [(17, 18)]}
        self.assertFalse(fp.eligible(box, got[7]))
        self.assertTrue(fp.eligible(box, got[8]))
        meta = json.loads(rd(self.store + ".json"))
        meta["layers"][0]["up"]["type"] = 18
        wr(self.store + ".json", json.dumps(meta))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNotNone(fp.layers_from_k3xs(self.store)[meta["layers"][0]["layer"]].why)
            cfg = self.config([("a", 1 << 30, None)], source="k3xs")
        L = meta["layers"][0]["layer"]
        self.assertNotIn(L, cfg["layers"])
        self.assertIn(L, cfg["bank_layers"])

    def test_unsized_layer_is_reported(self):
        tensors = [(f"blk.9.ffn_{p}_exps.weight", [512, 3, NE], 99) for p in fp.PARTS]
        path = os.path.join(self.d, "odd.gguf")
        wr(path, gguf_bytes(tensors, [b"\0" * 64] * 3))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(fp.layers_from_gguf([path]), {})
        self.assertIn("layer 9: ggml type 99 has no block size here", err.getvalue())
        self.assertIn("left out of the bank model", err.getvalue())

    def test_bank_model_counts_layers_that_are_not_placed(self):
        rec = {L: len(self.records[(L, 0)]) for L in LAYERS}
        bank = 4 * rec[3] * 4
        full = self.config([("a", 1 << 30, None)], bank=bank)
        sub = self.config([("a", 1 << 30, None)], bank=bank, extra="layers = [3, 4]")
        self.assertEqual(sorted(sub["layers"]), [3, 4])
        self.assertEqual(sorted(sub["bank_layers"]), sorted(LAYERS))
        b_full, _, s_full, _, c_full = fp.make_plan(full)
        b_sub, _, s_sub, st, c_sub = fp.make_plan(sub)
        self.assertEqual(s_full, s_sub, "a layers subset does not change the bank's slots")
        self.assertEqual(b_full, b_sub)
        self.assertAlmostEqual(c_full["bank"], c_sub["bank"])
        self.assertTrue(all(L in (3, 4) for L, _ in st["a"]["keys"]))
        self.assertAlmostEqual(c_sub["bank"] + sum(c_sub["boxes"].values()) + c_sub["nvme"], 1.0)

    def test_f53s_box(self):
        rec3 = len(self.records[(3, 0)])
        boxes = [("s", 1 << 30, "default"), ("q", 1 << 30, [(18, 23), (17, 23)])]
        # the synthetic 17/18 layers stand in for Flash's (f53s checks the record size and expert count)
        with mock.patch.object(fp, "F53S_RECORD", rec3), mock.patch.object(fp, "F53S_NEXP", NE):
            cfg = self.config(boxes, servers={"s": "f53s"})
            self.assertEqual(cfg["boxes"][0]["combos"], fp.F53S_COMBOS)
            out = os.path.join(self.d, "out")
            plan = fp.write_plan(cfg, out)
            keys = [tuple(map(int, l.split())) for l in rd(os.path.join(out, "s.set")).splitlines()]
            self.assertEqual(sorted(keys), sorted(k for k in self.cnt if LAYERS[k[0]] == (17, 18)))
            self.assertEqual(plan["boxes"]["s"]["unserved_combos"], [])
            # f53s's index: "gid offset", two columns
            off = 0
            for (L, x), line in zip(keys, rd(os.path.join(out, "s.idx")).splitlines()):
                self.assertEqual(line.split(), [str(L * NE + x), str(off)])
                off += rec3
            fp.bundle(cfg, out, "s")
            self.assertEqual(rd(os.path.join(out, "s.bin"), "rb"), b"".join(self.records[k] for k in keys))
            # a four-column line is refused for an f53s box
            wr(os.path.join(out, "s.idx"), rd(os.path.join(out, "q.idx")))
            with self.assertRaises(ValueError):
                fp.bundle(cfg, out, "s")
            # for an f53q box listing the Q2 pairs, the plan names f53s as the server for 17/18 and says nothing
            # takes the IQ4_XS pairs
            self.config([("q", 1 << 30, None)])
            cpath = os.path.join(self.d, "c.toml")
            outp = io.StringIO()
            with contextlib.redirect_stdout(outp):
                fp.main(["plan", cpath, os.path.join(self.d, "out2")])
            self.assertIn('server = "f53s" and combos = [[17, 18]]', outp.getvalue())
            self.assertIn("no server takes 17/23, 18/23 yet", outp.getvalue())
        # a record that is not f53s's is not placed on an f53s box
        cfg = self.config(boxes, servers={"s": "f53s"})
        st = fp.make_plan(cfg)[3]
        self.assertEqual(st["s"]["keys"], [])
        with self.assertRaises(ValueError):
            self.config([("s", 1 << 30, None)], servers={"s": "f53s"})
        with self.assertRaises(ValueError):
            self.config([("s", 1 << 30, None)], servers={"s": "f99"})

    def test_idx_that_does_not_match_the_model_raises(self):
        cfg = self.config([("a", 1 << 30, None)])
        out = os.path.join(self.d, "out")
        fp.write_plan(cfg, out)
        idx = os.path.join(out, "a.idx")
        good = rd(idx).splitlines()
        for i, bad in ((1, lambda v: [v[0], str(int(v[1]) + 1), v[2], v[3]]),   # offset
                       (0, lambda v: [v[0], v[1], v[3], v[3]])):                 # types
            lines = list(good)
            lines[i] = " ".join(bad(lines[i].split()))
            wr(idx, "\n".join(lines) + "\n")
            with self.assertRaises(ValueError):
                fp.bundle(cfg, out, "a")
            self.assertFalse(os.path.exists(os.path.join(out, "a.bin")), "nothing is written for a bad index")

    def test_stdout_bundle_and_throttle_match_the_file(self):
        rec3 = len(self.records[(3, 0)])
        cfg = self.config([("a", 7 * rec3, None)], bank=3 * rec3 * 4)
        out = os.path.join(self.d, "out")
        fp.write_plan(cfg, out)
        digest, n = fp.bundle(cfg, out, "a")
        data = rd(os.path.join(out, "a.bin"), "rb")
        os.remove(os.path.join(out, "a.bin"))
        cpath = os.path.join(self.d, "c.toml")
        raw = io.BytesIO()
        stdout = io.TextIOWrapper(raw)
        t0 = time.monotonic()
        with mock.patch.object(sys, "stdout", stdout), contextlib.redirect_stderr(io.StringIO()):
            fp.main(["bundle", cpath, out, "a", "--stdout", "--max-mbps", "0.1"])
        self.assertGreaterEqual(time.monotonic() - t0, 0.9 * n / 0.1e6, "--max-mbps paces the stream")
        self.assertEqual(raw.getvalue(), data)
        self.assertFalse(os.path.exists(os.path.join(out, "a.bin")), "--stdout writes no local copy")
        self.assertEqual(rd(os.path.join(out, "a.bin.sha256")), f"{digest}  a.bin\n")
        self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_reader_direct_path_and_fallback(self):
        path = os.path.join(self.d, "blob")
        blob = self.rng.randbytes(3 * fp.MIB + 777)
        wr(path, blob)

        def direct_reader(**kw):
            r = fp.Reader(**kw)
            r.fds[path] = (os.open(path, os.O_RDONLY), True)  # tmpfs refuses O_DIRECT: stand in a plain fd for it
            return r

        r = direct_reader()
        self.assertEqual(r.read(path, 5000, 123), blob[5000:5123])  # unaligned span inside one 4 KiB-aligned read
        small = r.buf
        self.assertEqual(r.read(path, 1, 2 * fp.MIB + 10), blob[1:2 * fp.MIB + 11])  # grows the buffer
        self.assertTrue(small.closed, "the old buffer is closed when it grows")
        self.assertTrue(r.fds[path][1])
        r.close()
        for fake in (mock.Mock(side_effect=OSError(22, "Invalid argument")), mock.Mock(return_value=0)):
            r = direct_reader()
            err = io.StringIO()
            with mock.patch.object(fp.os, "preadv", fake), contextlib.redirect_stderr(err):
                self.assertEqual(r.read(path, 4096 + 5, 100), blob[4101:4201])
            self.assertIn("warning: " + path, err.getvalue())
            self.assertFalse(r.fds[path][1], "the file is read buffered from then on")
            r.close()
            r = direct_reader(require_direct=True)
            with mock.patch.object(fp.os, "preadv", fake), self.assertRaises(OSError):
                r.read(path, 0, 100)
            r.close()
        # an O_DIRECT open that fails (tmpfs) warns, or raises with require_direct
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            r = fp.Reader()
            self.assertEqual(r.read(path, 10, 10), blob[10:20])
            r.close()
        if not r.fds and "O_DIRECT open failed" not in err.getvalue():
            return  # the test directory's filesystem takes O_DIRECT: nothing to fall back from
        with self.assertRaises(OSError):
            fp.Reader(require_direct=True).read(path, 0, 10)


if __name__ == "__main__":
    unittest.main()
