# extract 8 records (gate|up|down) of one layer from the K3XS store into recs8-l<L>.bin
import json, os, sys
st = "/srv/glm-5.3-flash/store/glm53flash-q2.k3xs"
j = json.load(open(st + ".json"))
L = int(sys.argv[1]); ex = [int(e) for e in sys.argv[2].split(",")]
lay = [l for l in j["layers"] if l["layer"] == L][0]
fd = os.open(st, os.O_RDONLY)
with open("recs8-l%d.bin" % L, "wb") as f:
    for e in ex:
        off = lay["base_offset"] + e * lay["record_size"]
        b = os.pread(fd, lay["record_size"], off); assert len(b) == lay["record_size"]
        f.write(b)
print(L, lay["gate"]["type"], lay["down"]["type"], lay["record_size"])
