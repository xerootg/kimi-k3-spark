#include "kt_trellis.h"

size_t wl_kt_row_bytes(int ty, size_t ncols) {
    return kt_row_bytes(ty, ncols);
}

void wl_kt_lut_init(uint64_t * iq3_mag, uint32_t * iq4_s8) {
    if (iq3_mag == NULL || iq4_s8 == NULL) {
        return;
    }
    kt_trellis_lut_init_arrays(iq3_mag, iq4_s8);
}

uint64_t wl_kt_fnv1a64_row(
    int ty,
    const uint8_t * row,
    size_t ncols,
    const uint64_t * iq3_mag,
    const uint32_t * iq4_s8
) {
    if (!kt_is_trellis(ty) || row == NULL || iq3_mag == NULL || iq4_s8 == NULL) {
        return 0;
    }
    return kt_fnv1a64_row_lut_arrays(iq3_mag, iq4_s8, ty, row, ncols);
}

void wl_kt_unpack_row(
    int ty,
    const uint8_t * row,
    size_t ncols,
    const uint64_t * iq3_mag,
    const uint32_t * iq4_s8,
    float * out_row_d,
    int8_t * out_scales,
    int8_t * out_weights
) {
    if (!kt_is_trellis(ty) || row == NULL || iq3_mag == NULL || iq4_s8 == NULL ||
        out_row_d == NULL || out_scales == NULL || out_weights == NULL) {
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
            kt_unpack32_lut_arrays(
                iq3_mag, iq4_s8, ty, blk, ib32, out_weights + kb * KT_QK + (size_t)ib32 * KT_SUB);
        }
    }
}

void wl_kt_dequant_row_ref(
    int ty,
    const uint8_t * row,
    size_t ncols,
    const uint64_t * iq3_mag,
    const uint32_t * iq4_s8,
    float * dst
) {
    if (!kt_is_trellis(ty) || row == NULL || iq3_mag == NULL || iq4_s8 == NULL || dst == NULL ||
        ncols == 0 || (ncols % KT_QK) != 0) {
        return;
    }
    kt_dequant_row_lut_arrays(iq3_mag, iq4_s8, ty, row, ncols, dst);
}

int64_t wl_kt_dot_row_i8(
    int ty,
    const uint8_t * row,
    size_t ncols,
    const uint64_t * iq3_mag,
    const uint32_t * iq4_s8,
    const int8_t * q8
) {
    if (!kt_is_trellis(ty) || row == NULL || iq3_mag == NULL || iq4_s8 == NULL || q8 == NULL ||
        ncols == 0 || (ncols % KT_QK) != 0) {
        return 0;
    }
    const size_t nb     = ncols / KT_QK;
    const size_t bbytes = kt_block_bytes(ty);
    const uint8_t * blk = row + 4;
    int64_t total       = 0;
    for (size_t kb = 0; kb < nb; ++kb, blk += bbytes) {
        for (int ib32 = 0; ib32 < KT_NSUB; ++ib32) {
            total += (int64_t)kt_dot32_scaled_lut_arrays(
                iq3_mag, iq4_s8, ty, blk, ib32, q8 + kb * KT_QK + (size_t)ib32 * KT_SUB);
        }
    }
    return total;
}
