# Exact spec: the GB10's CUDA Q5_K GEMV for one decode column (2026-12-01)

Source: upstream llama.cpp 547208dc + the fork's patch stack as built on the Spark (`~/kf/src`, CUDA 13.0, sm_121a,
`-O3 -use_fast_math`). Kernels: `quantize_q8_1` (ggml-cuda/quantize.cu), `mul_mat_vec_q<GGML_TYPE_Q5_K, 1, false,
false, false>` (ggml-cuda/mmvq.cu) with `vec_dot_q5_K_q8_1` (ggml-cuda/vecdotq.cuh). Every float instruction below
was read from the SASS of `~/kf/src/build/bin/libggml-cuda.so` (`cuobjdump -sass`; extracts in `sass/`). Where the C++
leaves the order to the compiler (`+=` of a product, `a*b - c*d`), the SASS decides, and the decision is marked **SASS**.

Validated: the scalar reference `q5k_ref.cpp` reproduces the Spark dumps (`~/kf/exacttp/q5k-*`) bit for bit on the
Spark (aarch64, GCC) and on nuc2 (x86-64, GCC 13): 0 of 8192 rows differ at K=4096, 0 of 4096 at K=2048, for both
the production dispatch (4 warps) and the non-batch-invariant dispatch (8 warps). A control run with the wrong warp
count differs in 4924 of 8192 rows by 1 to 2 ulp, so the reduction order below is load-bearing, not decorative.

## 0. Notation

fp32 = IEEE binary32, round to nearest even. **Every FADD/FMUL/FFMA carries `.FTZ`**: a denormal input is read as a
signed zero and a denormal result is written as a signed zero. `fma(a,b,c)` is one rounding. `h2f` is the exact
half->float conversion (SASS: `HADD2.F32 R, -RZ, R.H0_H0`, exact). `f2h` is round-to-nearest-even float->half
(`F2FP.F16.F32.PACK_AB`, half subnormals are produced, overflow -> inf). `MUFU.RCP` is the hardware reciprocal:
emulated from the 2^23-entry table `rcp.bin` generated and verified exhaustively on the GB10 in `tools/bitexact/mufu`
(the same table the exact expert kernels use). NaNs produced by the GPU are the canonical `0x7fffffff`.

Integer ops (`IDP.4A.S8.S8` = dp4a, `IMAD`, shifts, masks) are exact and their order is irrelevant.

## 1. Dispatch: which kernel variant production runs

`mul_mat_vec_q_switch_ncols_dst<Q5_K>` with `ncols_dst = 1`, `ids = nullptr` (dense matrix), on GB10
(`MMVQ_PARAMETERS_GB10`). Production llama-server (read from the container's environment on 2026-12-01) sets
`GGML_CUDA_BATCH_INVARIANT=1` and `GGML_CUDA_BI_FUSE=1`, so:

- `nwarps = 4` (generic table), `rows_per_cuda_block = 1`, `warp_size = 32`, 128 threads per output row.
- `small_k` is false for K = 4096 and K = 2048 (`blocks_per_row = K/256` is not < `nwarps * 2 = 8`). It would be true
  only for K < 2048, and it changes nothing arithmetically anyway (same warps and K partition per row; it just packs
  more rows into a block).
- `halve_iters` is false (batch-invariant mode disables it). **Without** `GGML_CUDA_BATCH_INVARIANT`, K = 4096 would
  use `halve_iters` = 8 warps (one block per thread), and the result differs (dump `q5k-4096x8192-nobi`, digest
  f381acf793f82059 versus 2cf03c24c21bbd8d). The reference takes `nwarps` as a parameter and matches both.

Constants: `qk = 256`, `qi = QI5_K = 32`, `vdr = VDR_Q5_K_Q8_1_MMVQ = 2`, so `qi/vdr = 16` threads per Q5_K block and
`blocks_per_iter = vdr * nwarps * 32 / qi = 2 * nwarps` (8 in production).

## 2. The input: quantize_q8_1 (one block of 32 floats x[0..31] -> 32 int8 + half2 (d, s))

Identical to tools/bitexact/SPEC.md section 2 (same kernel, same SASS: `sass/sass-quantize-q8_1.txt`).

    a_i  = fadd(|x_i|, -0)                         # FADD.FTZ |x|, -RZ   (denormal |x| -> 0)
    amax = butterfly_max(a_i)                      # FMNMX.FTZ, xor 16,8,4,2,1: every lane ends equal to the tree
                                                   # L1[j]=max(a[j],a[j+16]) j<16; L2[j]=max(L1[j],L1[j+8]); ... ; max(L4[0],L4[1])
    sum  = butterfly_add(x_i)                      # FADD.FTZ, same tree
    d    = fmul(amax, 0x3C010204)                  # amax * (float)(1/127) = 0.0078740157186985015869f; NOT a division
    if amax != 0:                                  # FSETP.NEU.FTZ
        r   = MUFU_RCP(d)
        v_i = fmul(r, x_i)                         # FMUL.FTZ
        t_i = fadd_RZ(v_i, copysign(0.5f, v_i))    # FADD.FTZ.RZ  (round toward zero)
        q_i = (int8)(int32) trunc(t_i)             # FRND.TRUNC, F2I.FTZ.TRUNC (saturating), low byte stored
    else q_i = 0
    ds = (f2h(d), f2h(sum))                        # ds.x = d, ds.y = sum (not used by Q5_K: the dot carries its own sum)

For |v| < 2^23 the RZ-add-then-trunc equals round-half-away-from-zero, which is what `round_away_to_int` in
`q5k_exact.h` implements. The input vector of length K is K/32 such blocks, block b holding x[32b .. 32b+31].

## 3. mul_mat_vec_q, one output row r (K/256 Q5_K blocks, 32*nwarps virtual threads)

Thread `tid = 32*w + l` (warp w = 0..nwarps-1, lane l = 0..31).

    kbx0 = tid / 16                  # first Q5_K block of this thread
    t    = tid % 16                  # sub-position inside a block; CUDA's iqs = 2*t  (kqs = vdr * (tid % 16))
    tmp  = +0.0f
    for kbx = kbx0; kbx < K/256; kbx += 2*nwarps:
        tmp = fadd(vec_dot(block[kbx], y[8*kbx ..], t), tmp)        # SASS: FADD.FTZ tmp = result + tmp (NOT fused)

For K = 4096 with 4 warps every thread does two blocks (kbx0 and kbx0 + 8); for K = 2048, one.

### 3.1 Block layout (ggml `block_q5_K`, 176 bytes)

| offset | field | meaning |
|---|---|---|
| 0 | half d | super-block scale of the scales |
| 2 | half dmin | super-block scale of the mins |
| 4 | uint8 scales[12] | 8 six-bit scales and 8 six-bit mins, packed |
| 16 | uint8 qh[32] | bit 4 of the 256 values: bit j of qh[p] is the high bit of value 32j + p |
| 48 | uint8 qs[128] | low 4 bits: byte 32q + p holds value 64q + p (low nibble) and 64q + 32 + p (high nibble) |

Sub-block s (= 32 values, s = 0..7) uses scale sc[s] and min mn[s]; s = 2q + i for quarter q and nibble i.

### 3.2 vec_dot_q5_K_q8_1(block, y, t): one thread, one block, 16 of its 256 values, two scales

Index decode (all exact):

    bq8_offset = 2 * (t / 4)                      # the first of the two q8_1 blocks (= sub-blocks) this thread touches
    sub        = 4 * (t % 4)                      # this thread's 4-byte lane inside each 16-byte half of a sub-block
    vl0 = u32(qs + 16*bq8_offset + sub)           # 4 bytes of low nibbles (values sub..sub+3 of sub-block 2q, high nibbles: 2q+1)
    vl1 = u32(qs + 16*bq8_offset + sub + 16)      # values 16+sub .. 16+sub+3
    vh0 = u32(qh + sub)      >> bq8_offset        # high bits; (vh >> i) & 1 per byte is the bit of sub-block 2q+i
    vh1 = u32(qh + sub + 16) >> bq8_offset
    j = bq8_offset / 2 = q, jm = j & 1, s0 = u16(scales + 2*jm), s2 = u16(scales + 2*(jm+2)), s4 = u16(scales + 2*(jm+4))
    if j >= 2: aux0 = ((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2);  aux1 = ((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)
    else:      aux0 = s0 & 0x3f3f;                                   aux1 = s2 & 0x3f3f
    sc[0] = aux0 & 0xff, sc[1] = aux0 >> 8  (scales of sub-blocks 2q, 2q+1);  mn[0] = aux1 & 0xff, mn[1] = aux1 >> 8

For i = 0, 1 (sub-block 2q + i; q8_1 block yb = y[8*kbx + bq8_offset + i]):

    d8_i  = h2f(yb.ds.x)
    u0 = u32(yb.qs + sub), u1 = u32(yb.qs + sub + 16)
    v0 = ((vl0 >> 4i) & 0x0f0f0f0f) | (((vh0 >> i) << 4) & 0x10101010)         # four 5-bit values, one per byte
    v1 = ((vl1 >> 4i) & 0x0f0f0f0f) | (((vh1 >> i) << 4) & 0x10101010)
    dot1_i = dp4a(v0, u0) + dp4a(v1, u1)                 # sum of 8 products (weights 0..31 x int8), exact
    dot2_i = dp4a(0x01010101, u0) + dp4a(0x01010101, u1) # sum of the same 8 int8 inputs, exact
    xd_i = (float)(dot1_i * sc[i])                        # IMAD then I2FP.F32.S32; |.| < 2^22 so exact
    xm_i = (float)(dot2_i * mn[i])

fp32 part, in this order (**SASS**; `sass/sass-q5k-n1-plain.txt` lines 763-797):

    sumf_d = fma(d8_0, xd_0, +0.0f)        # FFMA.FTZ R, d8, xd, RZ     (the += of the first product is an FMA with a zero addend)
    sumf_m = fma(d8_0, xm_0, +0.0f)
    sumf_d = fma(d8_1, xd_1, sumf_d)       # FFMA.FTZ
    sumf_m = fma(d8_1, xm_1, sumf_m)
    d = h2f(block.d), dmin = h2f(block.dmin)
    tM     = fmul(dmin, sumf_m)            # FMUL.FTZ
    result = fma(d, sumf_d, -tM)           # FFMA.FTZ R, sumf_d, d, -tM   : `dm5f.x*sumf_d - dm5f.y*sumf_m` contracts to one FMA on the d side

Note `fma(a, b, +0)` differs from `a*b` only in that an exact -0 product becomes +0.

### 3.3 Cross-warp sum (SASS lines 825-835)

Warps 1..nwarps-1 store `tmp` to shared memory; warp 0's lane l then does, in order,

    acc_l = tmp[w=0][l]
    for w = 1 .. nwarps-1: acc_l = fadd(acc_l, tmp[w][l])          # FADD.FTZ, warp order 0,1,2,3

### 3.4 Butterfly (warp_reduce_sum, SASS lines 837-863)

    for off in 16, 8, 4, 2, 1: acc_l = fadd(acc_l, acc_{l xor off})   # SHFL.BFLY + FADD.FTZ

Since fp32 addition is commutative, every lane ends with the same value, equal to the tree
`L1[j]=acc[j]+acc[j+16] (j<16); L2[j]=L1[j]+L1[j+8]; L3[j]=L2[j]+L2[j+4]; L4[j]=L3[j]+L3[j+2]; row=L4[0]+L4[1]`.
Lane 0 writes `dst[row] = acc_0`. No bias, gate or scale (no fusion in this instantiation).

## 4. What is left to the implementer (and what is not)

Fixed by this spec: every fp32 operation, its operands, its rounding and its position in the dependency chain. The
integer dot products may be computed any way that is exact (dp4a, vpdpbusd, maddubs+madd, scalar), and the 16
thread results of a block, the rows, and the blocks of different rows may be computed in any order and with any
vector width, because none of that changes which fp32 operations are performed on which values.

Not fixed: nothing. There is no MUFU, no transcendental, no division in the GEMV itself; the only table-dependent
step is `MUFU.RCP` in the input quantizer (once per 32 inputs, shared by all rows).

## Appendix A. Q6_K (same kernel skeleton, dumped and reproduced bit for bit, 0 of 8192 rows differ)

`vec_dot_q6_K_q8_1` with iqs = 2t (`block_q6_K`: ql[128] at 0, qh[64] at 128, int8 scales[16] at 192, half d at 208):

    bq8_offset = 4*(iqs/16) + (iqs%16)/8;  scale_offset = 8*(iqs/16) + (iqs%16)/4;  vh_shift = 2*((iqs%16)/8)
    vl[j] = u32(ql)[iqs + j];  vh[j] = u32(qh)[8*(iqs/16) + iqs%8 + j] >> vh_shift        (j = 0, 1)
    for i = 0, 1:  yb = y[8*kbx + bq8_offset + 2i], sc = scales[scale_offset + 4i] (int8)
        sumi = sum_j dp4a(((vl[j] >> 4i) & 0x0f0f0f0f) | (((vh[j] >> 4i) << 4) & 0x30303030), u_j) + dp4a(0xE0E0E0E0, u_j)
               with u_j = u32(yb.qs)[iqs%8 + j]                                        # value - 32 per byte, exact
        sumf = fma(h2f(yb.ds.x), (float)(sumi * sc), sumf)                              # FFMA.FTZ, first with +0
    d = h2f(block.d)
    tmp = fma(d, sumf, tmp)      # SASS (sass/sass-q6k-n1-plain.txt line 1579): `tmp += d*sumf` IS fused here, unlike Q5_K

Reductions as sections 3.3 and 3.4. The difference in fusion between Q5_K (FADD) and Q6_K (FFMA) is exactly the kind
of compiler decision that only the SASS can settle; both are pinned by the dumps.
