#!/usr/bin/env python3
"""Multi-stream A/B driver for the glm53-spark canary (window msab-2026-12-21).

Same prompt on every stream vs DISTINCT prompts, short and ~20k-token contexts, 1/2/3/4 streams.
One JSON line per round into --out; a summary and an md5 gate on stdout.

md5 gate: every stream's answer must equal the answer the same prompt gave alone in its first run
(reference file --ref, created by the first leg), and the standard / 16k fixtures must carry the ledger golds.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

sys.path.insert(0, "/srv/glm-5.3-flash")
import bench  # noqa: E402  (STD prompt and long_prompt, the ledger's fixtures)

GOLD = {"S": "ce2fc95752", "D16": "145c14aa8b"}
SHORT = [
    "Write a Python function that merges two sorted lists and explain it.",
    "Write a Rust function that parses an IPv4 address and explain it.",
    "Explain how the Linux kernel schedules threads, with a small C example.",
    "Write a TypeScript function that debounces an event handler and explain it.",
    "Write a Go function that reverses a linked list in place and explain it.",
    "Explain B-tree insertion and show a Python snippet.",
]
LONG_FILES = [
    "<fork-tree>/src/llama-arch.cpp",
    "<fork-tree>/src/llama-vocab.cpp",
    "<fork-tree>/tools/server/server-context.cpp",
    "<fork-tree>/src/llama-moe-cache.cpp",
]
LONG_TAIL = "\n\nExplain in one sentence what the code above does.\n"


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def md5(s):
    return hashlib.md5(s.encode()).hexdigest()[:10]


def n_tokens(url, text):
    return len(post(url + "/tokenize", {"content": text})["tokens"])


def build_long(url, path, target):
    """A prefix of a source file of about `target` tokens, then a question."""
    text = open(path, errors="replace").read()
    n = n_tokens(url, text)
    for _ in range(6):
        if n <= target and n >= target * 0.9:
            break
        text = text[: int(len(text) * target / n * 0.97)]
        n = n_tokens(url, text)
    return text + LONG_TAIL, n


class Driver:
    def __init__(self, url, leg, out, ref):
        self.url, self.leg = url, leg
        self.out = open(out, "a")
        self.ref = json.load(open(ref)) if os.path.exists(ref) else {}
        self.ref_path = ref
        self.results = []      # measured rounds
        self.mismatch = []     # (test, prompt id, md5, ref)
        self.failed = []       # rounds with an errored stream: the md5 gate fails on them

    # ---- one round: `prompts` concurrently, same body options
    def round(self, test, prompts, n_predict, cache_prompt, rnd, pid=None, measured=True):
        res = [None] * len(prompts)
        barrier = threading.Barrier(len(prompts))

        def worker(i):
            body = {"prompt": prompts[i], "temperature": 0, "seed": 1, "n_predict": n_predict,
                    "cache_prompt": cache_prompt, "ignore_eos": True}
            barrier.wait()
            s = time.time()
            try:
                d = post(self.url + "/completion", body)
                res[i] = (s, time.time(), d, None)
            except Exception as e:  # noqa: BLE001
                res[i] = (s, time.time(), None, repr(e)[:200])

        th = [threading.Thread(target=worker, args=(i,)) for i in range(len(prompts))]
        for x in th:
            x.start()
        for x in th:
            x.join()
        start = min(r[0] for r in res)
        end = max(r[1] for r in res)
        tps, md5s, pn, pms, errs = [], [], [], [], []
        gen = 0
        for i, (s, e, d, err) in enumerate(res):
            key = pid[i] if pid else "S"
            if d is None:
                errs.append(err)
                continue
            t = d["timings"]
            m = md5(d["content"])
            tps.append(t["predicted_per_second"])
            md5s.append(m)
            pn.append(t["prompt_n"])
            pms.append(t["prompt_ms"])
            gen += t["predicted_n"]
            if key not in self.ref:
                self.ref[key] = m
            elif self.ref[key] != m:
                self.mismatch.append((test, key, m, self.ref[key]))
        n = len(prompts)
        sum_tps = sum(tps)
        rec = {"leg": self.leg, "test": test, "round": rnd, "n": n, "ids": pid or ["S"] * n,
               "per_stream_tps": [round(x, 2) for x in tps], "pass_ms": round(1000 * n / sum_tps, 1) if sum_tps else None,
               "agg_tps": round(gen / (end - start), 2) if gen else None, "wall_s": round(end - start, 2), "gen": gen,
               "prompt_n": pn, "prompt_ms": [round(x) for x in pms], "md5": md5s, "errors": errs}
        print(json.dumps(rec), file=self.out, flush=True)
        print(json.dumps(rec), flush=True)
        if errs:
            self.failed.append(rec)
        if errs or not measured:
            return rec
        self.results.append(rec)
        return rec

    def test(self, name, groups, rounds, n_predict, cache_prompt, warm=True):
        """groups: lists of prompt ids, each list is one concurrent round variant. `warm`: one discarded pass first."""
        r = 0
        if warm:
            for g in groups:
                self.round(name, [self.P[k] for k in g], n_predict, cache_prompt, "warm", pid=list(g), measured=False)
        for r in range(rounds):
            for g in groups:
                self.round(name, [self.P[k] for k in g], n_predict, cache_prompt, r, pid=list(g))

    def summary(self):
        json.dump(self.ref, open(self.ref_path, "w"), indent=1, sort_keys=True)
        by = {}
        for rec in self.results:
            by.setdefault(rec["test"], []).append(rec)
        rows = []
        for test in ["S1", "S4", "D1", "D2", "D3", "D4", "D16", "L1", "L2", "L3", "L4"]:
            v = by.get(test)
            if not v:
                continue
            pm = [r["pass_ms"] for r in v if r["pass_ms"]]
            ps = [x for r in v for x in r["per_stream_tps"]]
            agg = [r["agg_tps"] for r in v if r["agg_tps"]]
            row = {"test": test, "rounds": len(v), "pass_ms_med": round(statistics.median(pm), 1) if pm else None,
                   "per_stream_tps_med": round(statistics.median(ps), 2) if ps else None,
                   "agg_tps_med": round(statistics.median(agg), 2) if agg else None,
                   "pass_ms_min": round(min(pm), 1) if pm else None, "pass_ms_max": round(max(pm), 1) if pm else None,
                   "errors": sum(len(r["errors"]) for r in v)}
            rows.append(row)
            print("SUMMARY " + json.dumps(row), flush=True)
        gold_bad = []
        for test in by:
            g = GOLD.get("D16") if test == "D16" else GOLD.get("S") if test.startswith("S") else None
            if g is None:
                continue
            for rec in by[test]:
                gold_bad += [f"{test} round {rec['round']}: {m} != {g}" for m in rec["md5"] if m != g]
        errored = sum(len(r["errors"]) for r in self.results) + sum(len(r["errors"]) for r in self.failed)
        ok = not self.mismatch and not gold_bad and not errored
        print("MD5GATE " + json.dumps({"leg": self.leg, "result": "PASS" if ok else "FAIL",
                                       "vs_reference": [list(x) for x in self.mismatch], "vs_gold": gold_bad,
                                       "errored_streams": errored}), flush=True)
        return rows, ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18100")
    p.add_argument("--leg", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--phases", default="S,D16,DS,WL,LS")
    p.add_argument("--n-predict", type=int, default=96)
    a = p.parse_args()
    d = Driver(a.url, a.leg, a.out, a.ref)
    d.P = {"S": bench.STD, "D16": bench.long_prompt(16384)}
    for i, s in enumerate(SHORT):
        d.P[f"d{i}"] = s
    phases = [x.strip() for x in a.phases.split(",") if x.strip()]
    t0 = time.time()
    np_ = a.n_predict
    if "S" in phases:
        d.test("S1", [["S"]], 1, 256, False)
        d.test("S4", [["S", "S", "S", "S"]], 1, 256, False)
    if "D16" in phases:
        d.round("D16", [d.P["D16"]], 128, True, "warm", pid=["D16"], measured=False)   # the 16k prefill, kept in the cache
        d.round("D16", [d.P["D16"]], 128, True, 1, pid=["D16"])
    if "DS" in phases:
        for i in range(len(SHORT)):
            d.round("D1", [d.P[f"d{i}"]], np_, True, "warm", pid=[f"d{i}"], measured=False)   # first pass prefills and caches
        for i in range(len(SHORT)):
            d.round("D1", [d.P[f"d{i}"]], np_, True, 1, pid=[f"d{i}"])
        d.test("D2", [["d0", "d1"], ["d2", "d3"], ["d4", "d5"]], 1, np_, True, warm=False)
        d.test("D3", [["d0", "d1", "d2"], ["d3", "d4", "d5"]], 1, np_, True, warm=False)
        d.test("D4", [["d0", "d1", "d2", "d3"], ["d2", "d3", "d4", "d5"]], 2, np_, True, warm=False)
    if "WL" in phases or "LS" in phases:
        for i, f in enumerate(LONG_FILES):
            text, n = build_long(a.url, f, 20000)
            d.P[f"l{i}"] = text
            print(json.dumps({"leg": a.leg, "long_prompt": i, "file": f, "tokens": n}), flush=True)
    if "WL" in phases:
        for i in range(len(LONG_FILES)):
            d.round("L1", [d.P[f"l{i}"]], np_, True, "pre", pid=[f"l{i}"], measured=False)   # the 20k-token prefill lives here
    if "LS" in phases:
        for i in range(len(LONG_FILES)):
            d.round("L1", [d.P[f"l{i}"]], np_, True, 1, pid=[f"l{i}"])
        d.test("L2", [["l0", "l1"], ["l2", "l3"], ["l0", "l2"]], 1, np_, True, warm=False)
        d.test("L3", [["l0", "l1", "l2"], ["l1", "l2", "l3"]], 1, np_, True, warm=False)
        d.test("L4", [["l0", "l1", "l2", "l3"]], 2, np_, True, warm=False)
    rows, ok = d.summary()
    print(json.dumps({"leg": a.leg, "driver_seconds": round(time.time() - t0, 1), "md5gate": "PASS" if ok else "FAIL"}), flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
