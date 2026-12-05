#!/usr/bin/env python3
"""The GB10 MMQ tiled/split rule of f53q mmq_tiled (launch_mul_mat_q: one block per tile when it fills >= 90 % of
the last wave on 48 SMs), evaluated for every channel count 1..2^20 and every column tile count T <= 2048 gives."""
Js=[8,16,24,32,40,48,64,80,96,112,128]
def jb(T):
    best,nb=8,1<<62
    for J in Js:
        if nb<=1: break
        n=-(-T//J)
        if n<nb: nb,best=n,J
    return best
ntxs=sorted({-(-T//jb(T)) for T in range(1,2049)})
split=[]
for nch in range(1,1<<20):
    for rows in (16,32):
        for ntx in ntxs:
            nt=ntx*rows*nch; w=-(-nt//48)
            if 100*nt//(48*w)<90: split.append((nch,rows,ntx))
print("ntx values",ntxs)
print("split cases:",len(split),"max nch",max(s[0] for s in split))
print("nch>=289 split:",[s for s in split if s[0]>288][:5])
print("nch=288 split:",[s for s in split if s[0]==288])
