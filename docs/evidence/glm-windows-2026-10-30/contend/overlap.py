#!/usr/bin/env python3
"""Per-kernel-family overlap and duration comparison of two nsys cuda_gpu_trace CSVs (A: host bank, B: device bank).
For each family: median duration per launch, and the fraction of its runtime during which a kernel of the expert
stream (mul_mat_vec_q_moe) is running concurrently."""
import csv, sys, re, statistics, collections
def fam(n):
    if "mul_mat_vec_q_moe" in n: return "experts(moe)"
    if "mul_mat_vec_q<" in n:
        t = n.split("(ggml_type)")[1].split(",")[0]
        return {"13":"spine Q5_K","14":"spine Q6_K","8":"spine Q8_0","12":"output Q4_K"}.get(t,"mmvq T"+t)
    if "mul_mat_vec_f" in n: return "router F32"
    if "quantize_q8_1" in n: return "quantize"
    if "rms_norm" in n: return "rms_norm"
    if "gated_delta_net" in n: return "gdn"
    if "dsv4_hc" in n: return "hc"
    if "ssm_conv" in n: return "ssm_conv"
    if "memcpy" in n or "memset" in n: return "memcpy"
    if "k_bank_request" in n: return "bank_request"
    return "small"
def load(p):
    rows=[]
    for r in csv.DictReader(open(p)):
        try: rows.append((int(r["Start (ns)"]), int(r["Duration (ns)"]), r["Name"]))
        except: pass
    rows.sort(); return rows
def analyse(p):
    rows=load(p)
    moe=[(s,s+d) for s,d,n in rows if "mul_mat_vec_q_moe" in n]
    moe.sort()
    import bisect
    starts=[a for a,b in moe]
    out=collections.defaultdict(lambda: {"n":0,"dur":[],"ovl":0.0,"tot":0.0})
    for s,d,n in rows:
        f=fam(n); e=s+d; o=out[f]; o["n"]+=1; o["dur"].append(d); o["tot"]+=d
        if f=="experts(moe)": continue
        # overlapped time with any moe interval
        i=bisect.bisect_right(starts, e)
        ov=0
        for j in range(max(0,i-50), i):
            a,b=moe[j]
            lo=max(a,s); hi=min(b,e)
            if hi>lo: ov+=hi-lo
        o["ovl"]+=min(ov,d)
    return out
A=analyse(sys.argv[1]); B=analyse(sys.argv[2])
print(f"{'family':14s} {'n/A':>6s} {'medA us':>8s} {'medB us':>8s} {'B/A':>6s} {'ovlA%':>6s} {'ovlB%':>6s}")
for f in sorted(A, key=lambda k:-A[k]["tot"]):
    a=A[f]; b=B.get(f)
    ma=statistics.median(a["dur"])/1e3; mb=statistics.median(b["dur"])/1e3 if b else float("nan")
    oa=100*a["ovl"]/a["tot"] if a["tot"] else 0; ob=100*b["ovl"]/b["tot"] if b and b["tot"] else 0
    print(f"{f:14s} {a['n']:6d} {ma:8.1f} {mb:8.1f} {mb/ma:6.2f} {oa:6.1f} {ob:6.1f}")
