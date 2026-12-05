#!/usr/bin/env python3
"""Wire test of f53q's prompt-batch request (magic 0x4E460000) against a running `f53q serve`.

Each prompt-batch reply row is compared byte for byte with the row the old one-warp MoE request (0x4E450000, one
pair, one token) gives for the same (gid, token). Three requests: pairs grouped by gid in ascending order (as the
engine sends them), the same pairs shuffled (the not-grouped fallback), and a grouped request with one gid the
server does not hold (its row must be NaN). Also reports when the first reply bytes arrived against the last, to
show the rows are sent per expert group. Standard library only.

usage: mtclient.py <port> <layer> <expert,expert,...> <ntok> [seed]
"""
import array, random, socket, struct, sys, time

D = 4096
port, layer = int(sys.argv[1]), int(sys.argv[2])
experts = [int(e) for e in sys.argv[3].split(",")]
ntok = int(sys.argv[4])
rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
s = socket.create_connection(("127.0.0.1", port))
s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def recv_exact(n, stamps=None):
    buf = bytearray()
    while len(buf) < n:
        b = s.recv(min(n - len(buf), 1 << 20))
        if not b:
            raise SystemExit("server closed the connection")
        if stamps is not None:
            stamps.append(time.perf_counter())
        buf += b
    return bytes(buf)


x = array.array("f", (rng.gauss(0.0, 1.0) * (0.3 if t % 2 else 2.0) for t in range(ntok) for _ in range(D)))
xb = x.tobytes()


def prompt_batch(pairs):
    hdr = struct.pack("<6i", 0x4E460000, len(pairs), ntok, 7, layer, 0)
    body = struct.pack("<%di" % (2 * len(pairs)), *[v for p in pairs for v in p])
    t0 = time.perf_counter()
    s.sendall(hdr + body + xb)
    stamps = []
    rows = recv_exact(len(pairs) * D * 4, stamps)
    return [rows[i * D * 4:(i + 1) * D * 4] for i in range(len(pairs))], stamps[0] - t0, stamps[-1] - t0


ref_cache = {}


def single(gid, tok):   # old wire: int32 hdr[4 + 2*32] = { magic|k, ntok, seq, 0, (gid, tok) x k }, then ntok inputs
    if (gid, tok) not in ref_cache:
        hdr = [0x4E450000 | 1, 1, 0, 0, gid, 0] + [0] * 62
        s.sendall(struct.pack("<68i", *hdr) + xb[tok * D * 4:(tok + 1) * D * 4])
        ref_cache[(gid, tok)] = recv_exact(D * 4)
    return ref_cache[(gid, tok)]


gids = [layer * 288 + e for e in experts]
pairs = []
for g in sorted(gids):   # each expert takes a random subset of the tokens, ascending
    pairs += [(g, t) for t in range(ntok) if rng.random() < rng.choice((0.2, 0.5, 0.9))]
shuffled = pairs[:]
rng.shuffle(shuffled)
missing = layer * 288 + next(e for e in range(288) if e not in experts)
with_missing = sorted(pairs + [(missing, 0), (missing, ntok - 1)])
fail = 0
for name, req in (("grouped", pairs), ("shuffled", shuffled), ("grouped, one gid not held", with_missing)):
    rows, first, last = prompt_batch(req)
    bad = nan_ok = 0
    for (g, t), r in zip(req, rows):
        if g == missing:
            v = array.array("f", r)
            nan_ok += all(f != f for f in v)
            continue
        bad += r != single(g, t)
    nmiss = sum(1 for g, _ in req if g == missing)
    print("%-26s %5d pairs, %d tokens: %d rows differ from the single-pair requests, %d of %d NaN rows correct; "
          "first reply bytes after %.1f ms, last after %.1f ms" % (name, len(req), ntok, bad, nan_ok, nmiss, first * 1e3, last * 1e3))
    fail |= bad != 0 or nan_ok != nmiss
print("wire test", "FAILED" if fail else "passed")
sys.exit(1 if fail else 0)
