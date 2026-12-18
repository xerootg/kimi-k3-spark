// Deterministic synthetic expert records and activations for the GPU-anchored row digest: flashrow.cpp `synth` runs
// them through the production ggml CUDA kernels on the GB10, test_kt.cpp Gate E through f53q's rows, and both print
// the FNV-1a digest of every gate, up and down row. Integer arithmetic and exact power-of-two scaling only, so every
// platform and compiler builds the same bytes.
//
// Activations: each 32-value block holds integer multiples of 2^k (k = -6..3) with |x| = 127 * 2^k somewhere, so
// quantize_q8_1 is exact on both sides (d = 127 * 2^k * fl(1/127) = 2^k exactly, q = x / 2^k) and needs no MUFU
// table; the down rows take such activations directly (no SwiGLU, which needs the GB10 tables). The rows themselves,
// integer dots, scale formulas and float sequences are the parts under test.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace synth {
inline uint64_t next(uint64_t & s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
inline float pow2(int k) { const uint32_t u = uint32_t(127 + k) << 23; float f; memcpy(&f, &u, 4); return f; }
// bytes per 256-value block of the types the gate covers (the fp16 d is the block's first two bytes for all of them)
inline int block_bytes(int ty) { return ty == 17 ? 74 : ty == 18 ? 98 : ty == 23 ? 136 : 0; }
// one matrix of rows x (ncols / 256) blocks: random bytes, then each block's d a normal fp16 2^-e (1 + m / 1024), e 6..9
inline void matrix(int ty, int rows, int ncols, uint8_t * dst, uint64_t & s) {
    const size_t bb = (size_t) block_bytes(ty), n = size_t(rows) * size_t(ncols / 256) * bb;
    for (size_t i = 0; i < n; i += 8) { const uint64_t r = next(s); memcpy(dst + i, &r, n - i < 8 ? n - i : 8); }
    for (size_t b = 0; b < n / bb; ++b) {
        const uint64_t r = next(s);
        const uint16_t h = uint16_t(((15 - 6 - int(r % 4)) << 10) | ((r >> 8) & 1023));
        memcpy(dst + b * bb, &h, 2);
    }
}
inline size_t gate_bytes(int gt) { return size_t(2048) * (4096 / 256) * block_bytes(gt); }
inline size_t down_bytes(int dt) { return size_t(4096) * (2048 / 256) * block_bytes(dt); }
inline size_t record_bytes(int gt, int dt) { return 2 * gate_bytes(gt) + down_bytes(dt); }
// 8 records gate|up|down (4096 -> 2048 -> 4096), record e at e * record_bytes
inline void records(int gt, int dt, uint8_t * dst, uint64_t seed) {
    uint64_t s = seed;
    const size_t g = gate_bytes(gt), rec = record_bytes(gt, dt);
    for (int e = 0; e < 8; ++e) {
        uint8_t * r = dst + size_t(e) * rec;
        matrix(gt, 2048, 4096, r, s);
        matrix(gt, 2048, 4096, r + g, s);
        matrix(dt, 4096, 2048, r + 2 * g, s);
    }
}
// n activations (n a multiple of 32)
inline void acts(float * x, int n, uint64_t & s) {
    for (int b = 0; b < n / 32; ++b) {
        const float sc = pow2(int(next(s) % 10) - 6);
        const int peak = int(next(s) % 32);
        for (int i = 0; i < 32; ++i) {
            int q = int(next(s) % 255) - 127;
            if (i == peak) q = (next(s) & 1) ? 127 : -127;
            x[32 * b + i] = float(q) * sc;
        }
    }
}
// the 8 records in a random order for one token
inline void perm8(int32_t * ids, uint64_t & s) {
    for (int k = 0; k < 8; ++k) ids[k] = k;
    for (int k = 7; k > 0; --k) { const int j = int(next(s) % uint64_t(k + 1)); const int32_t t = ids[k]; ids[k] = ids[j]; ids[j] = t; }
}
inline uint64_t fnv1a(uint64_t h, const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < len; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}
constexpr uint64_t FNV0 = 14695981039346656037ULL;
constexpr uint64_t SEED = 0x51a7e5eedULL;
}   // namespace synth
