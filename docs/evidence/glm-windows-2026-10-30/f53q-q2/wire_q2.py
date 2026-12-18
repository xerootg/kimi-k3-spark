#!/usr/bin/env python3
"""Replay GB10 flashrow cases against a running f53q over the wire, every row compared bit for bit.
usage: wire_q2.py <host> <port> <layer> <experts,8> <flashrow.bin> [...]   (one-warp MoE dumps)
Per case: the single-token request (magic 0x4E450000, all T*8 pairs), then the same pairs as one prompt batch
(0x4E460000, pairs grouped by record), then one MMQ-order prompt batch (0x4E470000), which a box answers with NaN
rows for IQ records (no MMQ-order rows for these types)."""
import socket, struct, sys, math
host, port, layer = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
exps = [int(x) for x in sys.argv[4].split(",")]
D, KMAX = 4096, 32
s = socket.create_connection((host, port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
def recvn(n):
    buf = bytearray()
    while len(buf) < n:
        c = s.recv(min(n - len(buf), 1 << 20))
        if not c: raise SystemExit("closed")
        buf += c
    return bytes(buf)
def i32(v): return [h if h < 2**31 else h - 2**32 for h in v]
tot = {"st": [0, 0], "pb": [0, 0], "pbq": [0, 0]}
for frb in sys.argv[5:]:
    b = open(frb, "rb").read()
    nc, T, NE = struct.unpack_from("<3i", b, 0); o = 12
    for ci in range(nc):
        x = b[o:o + T*D*4]; o += T*D*4
        ids = struct.unpack_from(f"<{T*NE}i", b, o); o += T*NE*4
        ref = b[o:o + T*NE*D*4]; o += T*NE*D*4
        pairs = [(t, k) for t in range(T) for k in range(NE)][:KMAX]
        hdr = [0x4E450000 | len(pairs), T, ci, layer]
        for (t, k) in pairs: hdr += [layer*288 + exps[ids[t*NE+k]], t]
        hdr += [0] * (4 + 2*KMAX - len(hdr))
        s.sendall(struct.pack(f"<{len(hdr)}i", *i32(hdr)) + x)
        rep = recvn(len(pairs)*D*4)
        for j, (t, k) in enumerate(pairs):
            tot["st"][0] += 1; tot["st"][1] += rep[j*D*4:(j+1)*D*4] != ref[(t*NE+k)*D*4:(t*NE+k+1)*D*4]
        pb = sorted(((t, k) for t in range(T) for k in range(NE)), key=lambda p: ids[p[0]*NE+p[1]])
        hdr = [0x4E460000, len(pb), T, ci, layer, 0]
        for (t, k) in pb: hdr += [layer*288 + exps[ids[t*NE+k]], t]
        s.sendall(struct.pack(f"<{len(hdr)}i", *i32(hdr)) + x)
        rep = recvn(len(pb)*D*4)
        for j, (t, k) in enumerate(pb):
            tot["pb"][0] += 1; tot["pb"][1] += rep[j*D*4:(j+1)*D*4] != ref[(t*NE+k)*D*4:(t*NE+k+1)*D*4]
        if ci == 0:
            hdr = [0x4E470000, len(pb), T, ci, layer, T, NE, 0]
            for (t, k) in pb: hdr += [layer*288 + exps[ids[t*NE+k]], t, ids[t*NE+k], t]
            s.sendall(struct.pack(f"<{len(hdr)}i", *i32(hdr)) + x)
            rep = recvn(len(pb)*D*4)
            for j in range(len(pb)):
                tot["pbq"][0] += 1; tot["pbq"][1] += not all(math.isnan(v) for v in struct.unpack_from(f"<{D}f", rep, j*D*4))
    print(f"{frb}: {nc} cases T={T}", flush=True)
print(f"single-token MoE order: {tot['st'][0]} rows, {tot['st'][1]} differ from the GB10; prompt batch: {tot['pb'][0]} rows, "
      f"{tot['pb'][1]} differ; MMQ-order batch: {tot['pbq'][0]} rows, {tot['pbq'][1]} not NaN")
