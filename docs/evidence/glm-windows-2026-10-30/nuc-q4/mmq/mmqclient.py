#!/usr/bin/env python3
"""Wire test of f53q's MMQ-order prompt batch (magic 0x4E470000) against a running `f53q serve`.

Replays a flashrow_mmq dump (GB10 rows at prompt-batch widths): per case, the sampled tokens are the request's inputs
and every (token, expert) of the dump is one pair (gid, tok, z = record index, rank = the token's position among that
expert's tokens in this request, token order) for a T-token launch over the dump's 8 expert channels; pairs are grouped by gid in ascending order, as the engine sends them. One extra pair names
a gid the server does not hold and must come back as a NaN row. Every other reply row is compared byte for byte with
the dump's GB10 row. Standard library only.

usage: mmqclient.py <port> <layer> <expert,expert,... (the dump's 8 records, in record order)> <dump.bin>
"""
import math, socket, struct, sys

D = 4096
port, layer = int(sys.argv[1]), int(sys.argv[2])
experts = [int(e) for e in sys.argv[3].split(",")]
data = open(sys.argv[4], "rb").read()
nc, S, K, NE, T = struct.unpack_from("<5i", data, 0)
assert NE == 8 == len(experts)
s = socket.create_connection(("127.0.0.1", port))
s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def recv_exact(n):
    buf = bytearray()
    while len(buf) < n:
        b = s.recv(min(n - len(buf), 1 << 20))
        if not b:
            raise SystemExit("server closed the connection")
        buf += b
    return bytes(buf)


# The ranks below are among the sampled tokens, not the launch's tokens. They pick the right column tile only when
# the launch has one column tile or does not split K (then the tile does not change any row); refuse other dumps.
JS = [8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128]
def jbest(t):
    best, nb = 8, 1 << 62
    for j in JS:
        if nb <= 1:
            break
        n = -(-t // j)
        if n < nb:
            nb, best = n, j
    return best
def tiled(t, nch, nrows):
    ntiles = -(-t // jbest(t)) * (nrows // 128) * nch
    return 100 * ntiles // (48 * -(-ntiles // 48)) >= 90
if -(-T // jbest(T)) > 1 and not (tiled(T, NE, 2048) and tiled(T, NE, 4096)):
    raise SystemExit("%s: T=%d splits K with several column tiles; sampled ranks would be wrong" % (sys.argv[4], T))
missing = layer * 288 + next(e for e in range(288) if e not in experts)
per_tok = 4 + 4 * D + 4 * K + 4 * K * D
off = 20
rows = bad = 0
for c in range(nc):
    off += 32
    xs, pairs = [], []   # pairs: (gid, tok, z, rank, reference row bytes or None)
    for t in range(S):
        base = off + t * per_tok
        xs.append(data[base + 4:base + 4 + 4 * D])
        ids = struct.unpack_from("<%di" % K, data, base + 4 + 4 * D)
        for k, r in enumerate(ids):
            ro = base + 4 + 4 * D + 4 * K + 4 * D * k
            pairs.append((layer * 288 + experts[r], t, r, None, data[ro:ro + 4 * D]))
    off += S * per_tok
    pairs.sort(key=lambda p: p[0])   # stable: tokens ascending within an expert
    seen = {}
    for i, (g, t, z, _, ref) in enumerate(pairs):   # rank among the expert's tokens, 0-based, token order
        pairs[i] = (g, t, z, seen.get(g, 0), ref)
        seen[g] = seen.get(g, 0) + 1
    pairs.append((missing, 0, 0, 0, None))
    hdr = struct.pack("<8i", 0x4E470000, len(pairs), S, c, layer, T, NE, 0)
    body = b"".join(struct.pack("<4i", g, t, z, rk) for g, t, z, rk, _ in pairs)
    s.sendall(hdr + body + b"".join(xs))
    reply = recv_exact(len(pairs) * 4 * D)
    for i, (g, t, z, rk, ref) in enumerate(pairs):
        row = reply[i * 4 * D:(i + 1) * 4 * D]
        if ref is None:
            if not all(math.isnan(v) for v in struct.unpack_from("<%df" % D, row)):
                print("pair for a gid not held: not a NaN row"); bad += 1
            continue
        rows += 1
        if row != ref:
            bad += 1
            if bad <= 5:
                n = sum(1 for a, b in zip(row, ref) if a != b)
                print("case %d gid %d tok %d: %d bytes differ" % (c, g, t, n))
print("mmq wire layer %d %s: T=%d K=%d, %d cases, %d rows against the GB10, %d differ, NaN row for gid %d %s"
      % (layer, sys.argv[4].rsplit("/", 1)[-1], T, K, nc, rows, bad, missing, "ok" if bad == 0 else "?"))
sys.exit(1 if bad else 0)
