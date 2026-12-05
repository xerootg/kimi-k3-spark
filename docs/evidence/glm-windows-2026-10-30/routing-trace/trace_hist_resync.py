#!/usr/bin/env python3
"""Routing-trace histogram that resynchronizes across torn records.
The production trace (LLAMA_EXPERT_STORE_TRACE, append mode) carried five short gaps of 4-64 bytes where a record
was cut (a restart mid-write); tools/glm53/trace_hist.py stops at the first one. This reader accepts a record only
when what follows it is EOF, a torn header tail or a header with plausible fields (a torn payload cannot swallow the
next header, and a complete record before a truncated successor is kept), resynchronizes from the torn record's start,
and reports the bytes it skipped. Limit: around a torn record the boundary can be ambiguous (a cut header or payload
whose neighbours happen to look like valid fields); the reader then keeps one reading and skips the rest, so the counts
near each gap are exact only up to the bytes reported as skipped (here 160 bytes in five gaps, at most a few dozen ids
of three million selections). Every variant of the boundary rule tried on this trace gave the same coverage figures to
two decimals. Records: int32 layer, n_ids, kind (0 decode, 1 split early, 2 prompt bank, 3 prompt
staged), then n_ids int32 expert ids. Decode selections are kinds 0 and 1; prompts count toward 'seen' only.
usage: trace_hist_resync.py <trace.bin> [--csv out.csv]"""
import collections, struct, sys
path = sys.argv[1]
csv = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else ""
data = open(path, "rb").read(); n = len(data); NE = 288
counts = collections.defaultdict(lambda: [0]*NE); prompt = collections.defaultdict(lambda: [0]*NE); kinds = collections.Counter()
def hdr_ok(o):
    if o + 12 > n: return None
    l, k, kd = struct.unpack_from("<iii", data, o)
    return (l, k, kd) if 0 <= l <= 45 and 0 < k <= 20000 and kd in (0, 1, 2, 3) and o + 12 + 4*k <= n else None
def successor_ok(o):
    """what may follow a complete record: EOF, a torn header tail (fewer than 12 bytes), or a header whose fields are
    plausible even if its own payload is cut by EOF (that truncated successor is then skipped on its own)"""
    if n - o < 12: return True
    l, k, kd = struct.unpack_from("<iii", data, o)
    return 0 <= l <= 45 and 0 < k <= 20000 and kd in (0, 1, 2, 3)
def record_ok(o):
    """a whole record at o: plausible header, ids in range, and a plausible successor (so a torn payload cannot
    swallow the next record's header as ids)"""
    h = hdr_ok(o)
    if not h: return None
    l, k, kd = h; end = o + 12 + 4*k
    if not successor_ok(end): return None
    ids = struct.unpack_from("<%di" % k, data, o + 12)
    return (l, k, kd, ids) if all(0 <= x < NE for x in ids) else None
off = good = gaps = sel = 0; gap_bytes = 0
while off + 12 <= n:
    r = record_ok(off)
    if r:
        l, k, kd, ids = r
        good += 1; kinds[kd] += 1
        tgt = counts if kd in (0, 1) else prompt
        for x in ids: tgt[l][x] += 1
        sel += k if kd in (0, 1) else 0
        off += 12 + 4*k; continue
    # torn: resynchronize from the torn record's start, four bytes at a time, to the next whole record
    gaps += 1; o = off + 4
    while o + 12 <= n and not record_ok(o): o += 4
    gap_bytes += o - off; off = o
print(f"records {good} kinds {dict(sorted(kinds.items()))} decode selections {sel} gaps {gaps} ({gap_bytes} bytes skipped, {n - off} trailing bytes)")
never_total = 0; allc = []
for l in sorted(set(counts) | set(prompt)):
    c = counts[l]; tot = sum(c) or 1; srt = sorted(c, reverse=True)
    cov = [round(100*sum(srt[:k])/tot, 1) for k in (64, 128, 192, 256)]
    never = sum(1 for x in range(NE) if c[x] == 0 and prompt[l][x] == 0); never_total += never
    print(f"layer {l:3d}: decode sel {tot:8d}, never by any path {never:3d}/288, never in decode {sum(1 for v in c if v == 0):3d}, hottest 64/128/192/256 cover {cov[0]}/{cov[1]}/{cov[2]}/{cov[3]} %")
    allc += [(v, l, x) for x, v in enumerate(c)]
allc.sort(reverse=True); tot = sum(v for v, _, _ in allc)
for top in (4096, 6144, 8912, 9600):
    if tot == 0:
        print("no decode selections: coverage undefined (prompt-only or unrecoverable trace)"); break
    print(f"hottest {top} experts overall cover {100*sum(v for v, _, _ in allc[:top])/tot:.2f} % of decode selections")
nl = len(set(counts) | set(prompt))
print(f"overall never selected by any path: {never_total} of {nl*NE} ({100*never_total/max(1, nl*NE):.1f} %)")
if csv:
    with open(csv, "w") as f:
        f.write("layer,expert,decode_selections,prompt_selections\n")
        for l in sorted(set(counts) | set(prompt)):
            for x in range(NE): f.write(f"{l},{x},{counts[l][x]},{prompt[l][x]}\n")
