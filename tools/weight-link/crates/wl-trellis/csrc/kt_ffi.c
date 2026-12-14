#include "kt_trellis.h"

size_t wl_kt_row_bytes(int ty, size_t ncols) {
    return kt_row_bytes(ty, ncols);
}

uint64_t wl_kt_fnv1a64_row(int ty, const uint8_t * row, size_t ncols) {
    return kt_fnv1a64_row(ty, row, ncols);
}

void wl_kt_unpack_row(
    int ty,
    const uint8_t * row,
    size_t ncols,
    float * out_row_d,
    int8_t * out_scales,
    int8_t * out_weights
) {
    if (!kt_is_trellis(ty) || row == NULL || out_row_d == NULL || out_scales == NULL || out_weights == NULL) {
        return;
    }
    if (ncols == 0 || (ncols % KT_QK) != 0) {
        return;
    }
    *out_row_d          = kt_ldf32(row);
    const size_t nb     = ncols / KT_QK;
    const size_t bbytes = kt_block_bytes(ty);
    const uint8_t * blk = row + 4;
    for (size_t kb = 0; kb < nb; ++kb, blk += bbytes) {
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            out_scales[kb * KT_NSUB + (size_t)ib32] = (int8_t)kt_sub_scale(ty, blk, ib32);
            kt_unpack32(ty, blk, ib32, out_weights + kb * KT_QK + (size_t)ib32 * KT_SUB);
        }
    }
}

void wl_kt_dequant_row_ref(int ty, const uint8_t * row, size_t ncols, float * dst) {
    if (!kt_is_trellis(ty) || row == NULL || dst == NULL || ncols == 0 || (ncols % KT_QK) != 0) {
        return;
    }
    kt_dequant_row_ref(ty, row, ncols, dst);
}

int64_t wl_kt_dot_row_i8(int ty, const uint8_t * row, size_t ncols, const int8_t * q8) {
    if (!kt_is_trellis(ty) || row == NULL || q8 == NULL || ncols == 0 || (ncols % KT_QK) != 0) {
        return 0;
    }
    const size_t nb     = ncols / KT_QK;
    const size_t bbytes = kt_block_bytes(ty);
    const uint8_t * blk = row + 4;
    int64_t total       = 0;
    for (size_t kb = 0; kb < nb; ++kb, blk += bbytes) {
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            total += (int64_t)kt_dot32_scaled(
                ty, blk, ib32, q8 + kb * KT_QK + (size_t)ib32 * KT_SUB);
        }
    }
    return total;
}
