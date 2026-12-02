# Exact Q5_K GEMV on nuc2: bandwidth-bound, yes (2026-12-01)

Question (docs/EXACT_TENSOR_PARALLEL.md section 6.1): can a *bit-exact* portable implementation of the Spark's CUDA
Q5_K matrix-vector kernel run at memory speed on an Intel NUC, where the exact expert kernels reach only ~20 of the
assumed ~59 GB/s?

Answer: yes. The AVX2/AVX-VNNI implementation here is bit-identical to the GB10 on every output of every test and
reads Q5_K weights at **63.7 GB/s on 8 threads (81 % of the 78.4 GB/s this box streams on 8 threads) and 73.7 GB/s on
14 threads (90 % of the 81.8 GB/s streaming ceiling)**. The fork's assumption of a 59 GB/s ceiling was low: nuc2's
two DDR5-5600 SODIMMs (dmidecode: 2 x 32 GB, 5600 MT/s configured; theoretical 89.6 GB/s) stream at ~82 GB/s.

## Files

| file | what |
|---|---|
| `SPEC-q5k.md` | the arithmetic spec (every fp32 op, order, FTZ, reduction tree; Q6_K in appendix A), derived from source + SASS |
| `q5k_exact.h` | portable scalar implementation of the spec (quantize_q8_1, vec_dot Q5_K and Q6_K, row reduction) |
| `q5k_ref.cpp` | scalar reference checker against a Spark dump; `g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -pthread` |
| `q5k_fast.cpp` | fast exact x86 kernel + cold-cache bench + bit-exact check of every copy; `-O3 -mavx2 -mfma -mavxvnni` |
| `bw.cpp` | DRAM references: streaming read and a plain non-exact fp32 GEMV over the same bytes |
| `dump.cpp` | Spark side: random Q5_K/Q6_K matrix x random vector through ggml CUDA, dumps w.bin / x.f32 / y.f32 / meta.txt |
| `sass/` | `cuobjdump -sass` extracts of the three kernels from the Spark's libggml-cuda.so |

Dumps on the Spark: `~/kf/exacttp/{q5k-4096x8192,q5k-2048x4096,q6k-4096x8192,q5k-4096x8192-nobi}/` (the `-nobi` one
was produced without `GGML_CUDA_BATCH_INVARIANT`, i.e. the 8-warp `halve_iters` dispatch). Copies on nuc2 under
`~/exacttp/dumps/`. The MUFU.RCP table: Spark `~/k3bx/mufu/rcp.bin`, nuc2 `~/k3-bitexact/ref/mufu/rcp.bin`
(md5 36f6a6fa...). Nothing committed; nothing in production touched; GPU use was four sub-second runs.

## Exactness

| dump | kernel variant | Spark aarch64 (scalar ref) | nuc2 x86 (scalar ref) | nuc2 fast AVX-VNNI |
|---|---|---|---|---|
| Q5_K 4096x8192 (attn_q shape) | 4 warps (production env) | 0 / 8192 rows differ | 0 / 8192 | 0 / 376,832 floats (46 copies) |
| Q5_K 2048x4096 | 4 warps | 0 / 4096 | 0 / 4096 | 0 / 761,856 floats (186 copies) |
| Q5_K 4096x8192 `-nobi` | 8 warps (halve_iters) | 0 / 8192 | 0 / 8192 | 0 / 188,416 floats |
| Q6_K 4096x8192 | 4 warps | 0 / 8192 | 0 / 8192 | (no fast kernel written) |
| control: Q5_K 4096x8192 checked with 8 warps | wrong order | 4924 / 8192 differ, 1-2 ulp | | |

The control shows the reduction order is the part that matters: the same products summed in a different association
give 1-2 ulp differences in 60 % of rows. The maddubs/madd fallback build (no VNNI) is also bit-exact.

Inputs have a few deliberately awkward rows (values scaled 1e-3 and 40x) and q8 blocks (an all-zero block, a block
with a single 300.0 outlier); the dump program also reruns the GPU graph twice and asserts determinism.

## Speed on nuc2 (Core Ultra 5 225H: 4 P + 8 E + 2 LP-E cores, 62 GiB DDR5-5600, 1 GiB cold working set, best of 3-5)

| threads | exact Q5_K GEMV 4096x8192 | exact Q5_K 2048x4096 | plain fp32 GEMV (non-exact) | streaming read |
|---|---|---|---|---|
| 1 | 15.4 GB/s | 14.8 | 24.8 | 27.3 |
| 2 | 28.3 | | | |
| 4 | 44.9 (48.5 pinned to P-cores 0-3) | 41.5 | 64.1 | 69.0 |
| 6 | 55.6 | | | |
| 8 | **63.7** (63.6 pinned 0-7; 51.9 on E-cores 4-11 only) | 63.6 | 78.7 | 78.4 |
| 12 | 71.5 | | 79.9 | 81.6 |
| 14 | 73.7 | | 81.1 | 81.8 |

Reading: one thread is compute-bound (15 GB/s = about 50 cycles per 176-byte block; the fp32 GEMV does 25 on one
thread). From 8 threads on, the exact kernel is within 20 % of what any kernel can read on this box, and at 14 threads
within 10 %. The 8-thread figure is the one that matters for a shared box (the K8s load leaves ~8 cores); it is 2.8-3.2x
the exact expert kernels' 20-23 GB/s, which puts the "two NUCs, bandwidth-optimal exact kernels" row of the design
doc's table (~45 GB/s each) within reach with margin.

Per-thread work could still be trimmed (the scale broadcast is rebuilt per block, `_mm256_mullo_epi32` is slow on
E-cores, two rows per thread would overlap the fp32 tail with the next block's loads), which would mostly move the
4-thread number; the 8-14 thread numbers are already at the memory wall.

## Reproduce

    # Spark (needs GGML_BACKEND_PATH for the DL backends; the env vars pick the production dispatch)
    g++ -O2 -std=c++17 -I ../src/ggml/include dump.cpp -o dump -L ../src/build/bin -lggml -lggml-base -lggml-cuda -Wl,-rpath,$HOME/kf/src/build/bin
    GGML_BACKEND_PATH=$HOME/kf/src/build/bin GGML_CUDA_BATCH_INVARIANT=1 GGML_CUDA_BI_FUSE=1 ./dump q5_K 4096 8192 11 q5k-4096x8192
    g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -pthread q5k_ref.cpp -o q5k_ref && ./q5k_ref q5k-4096x8192 ~/k3bx/mufu/rcp.bin 4 16
    # nuc2
    g++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -mavx2 -mfma -mavxvnni -pthread q5k_fast.cpp -o q5k_fast
    ./q5k_fast dumps/q5k-4096x8192 ~/k3-bitexact/ref/mufu/rcp.bin 1024 1,4,8 3        # [total_MiB] [threads] [reps] [nwarps]
    g++ -O3 -std=c++17 -mavx2 -mfma -pthread bw.cpp -o bw && ./bw 1024 1,4,8,12,14
