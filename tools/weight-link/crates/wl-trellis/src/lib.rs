//! Safe Rust FFI bridge to `tools/glm53/kt_trellis.h` plus lossless target layout
//! transforms and exact FNV-1a-64 digest verification.

use std::ffi::c_int;
use std::fmt;
use std::sync::OnceLock;

use wl_core::{
    CoreError, ExpertDigest, FNV1A64_OFFSET_BASIS, FNV1A64_PRIME, KT_SUB_BLOCK_ELEMS, LayerSpec,
    LayoutTag, MatrixRole, QuantType, anchor_row,
};

struct CodebookLut {
    iq3_mag: Box<[u64]>,
    iq4_s8: Box<[u32]>,
}

fn trellis_lut() -> &'static CodebookLut {
    static LUT: OnceLock<CodebookLut> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut iq3_mag = vec![0u64; 65_536].into_boxed_slice();
        let mut iq4_s8 = vec![0u32; 65_536].into_boxed_slice();
        unsafe {
            wl_kt_lut_init(iq3_mag.as_mut_ptr(), iq4_s8.as_mut_ptr());
        }
        CodebookLut { iq3_mag, iq4_s8 }
    })
}

unsafe extern "C" {
    fn wl_kt_row_bytes(ty: c_int, ncols: usize) -> usize;
    fn wl_kt_lut_init(iq3_mag: *mut u64, iq4_s8: *mut u32);
    fn wl_kt_fnv1a64_row(
        ty: c_int,
        row: *const u8,
        ncols: usize,
        iq3_mag: *const u64,
        iq4_s8: *const u32,
    ) -> u64;
    fn wl_kt_unpack_row(
        ty: c_int,
        row: *const u8,
        ncols: usize,
        iq3_mag: *const u64,
        iq4_s8: *const u32,
        out_row_d: *mut f32,
        out_scales: *mut i8,
        out_weights: *mut i8,
    );
    fn wl_kt_dequant_row_ref(
        ty: c_int,
        row: *const u8,
        ncols: usize,
        iq3_mag: *const u64,
        iq4_s8: *const u32,
        dst: *mut f32,
    );
    fn wl_kt_dot_row_i8(
        ty: c_int,
        row: *const u8,
        ncols: usize,
        iq3_mag: *const u64,
        iq4_s8: *const u32,
        q8: *const i8,
    ) -> i64;
}

/// Errors from trellis FFI calls, row validation, or layout conversions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrellisError {
    Core(CoreError),
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    UnsupportedLayoutForType {
        quant: QuantType,
        layout: LayoutTag,
    },
    FfiSizeMismatch {
        quant: QuantType,
        expected: usize,
        ffi_got: usize,
    },
}

impl From<CoreError> for TrellisError {
    fn from(value: CoreError) -> Self {
        Self::Core(value)
    }
}

impl fmt::Display for TrellisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Core(err) => err.fmt(f),
            Self::LengthMismatch { expected, actual } => {
                write!(
                    f,
                    "buffer length {actual} does not match expected {expected}"
                )
            }
            Self::UnsupportedLayoutForType { quant, layout } => {
                write!(
                    f,
                    "layout '{}' is not supported for quantization {}",
                    layout.name(),
                    quant.name()
                )
            }
            Self::FfiSizeMismatch {
                quant,
                expected,
                ffi_got,
            } => write!(
                f,
                "kt_trellis.h row size {ffi_got} disagrees with core size {expected} for {}",
                quant.name()
            ),
        }
    }
}

impl std::error::Error for TrellisError {}

/// Verifies `kt_trellis.h` agrees on row byte sizes for trellis `QuantType`s.
pub fn ffi_row_bytes(quant: QuantType, ncols: u32) -> Result<usize, TrellisError> {
    let expected = usize::try_from(quant.row_bytes(ncols)?)
        .map_err(|_| TrellisError::Core(CoreError::ArithmeticOverflow("row_bytes usize")))?;
    if !quant.is_trellis() {
        return Ok(expected);
    }
    let ffi_got = unsafe { wl_kt_row_bytes(quant.as_u32() as c_int, ncols as usize) };
    if ffi_got != expected {
        return Err(TrellisError::FfiSizeMismatch {
            quant,
            expected,
            ffi_got,
        });
    }
    Ok(expected)
}

/// Computes the canonical 64-bit FNV-1a digest for one encoded row.
///
/// For `IQ3_KT` (154) and `IQ4_KT` (155), delegates directly to `kt_fnv1a64_row` in `kt_trellis.h`.
/// For non-trellis types, hashes `(ty_u8, row_bytes)` with identical FNV-1a-64 constants.
pub fn hash_canonical_row(quant: QuantType, row: &[u8], ncols: u32) -> Result<u64, TrellisError> {
    let expected = ffi_row_bytes(quant, ncols)?;
    if row.len() != expected {
        return Err(TrellisError::LengthMismatch {
            expected,
            actual: row.len(),
        });
    }
    if quant.is_trellis() {
        let lut = trellis_lut();
        let digest = unsafe {
            wl_kt_fnv1a64_row(
                quant.as_u32() as c_int,
                row.as_ptr(),
                ncols as usize,
                lut.iq3_mag.as_ptr(),
                lut.iq4_s8.as_ptr(),
            )
        };
        Ok(digest)
    } else {
        Ok(fnv1a64_typed_bytes(quant, row))
    }
}

/// Decodes one canonical trellis row via `kt_trellis.h` into `out_row_d`, `out_scales`, and `out_weights`.
pub fn unpack_trellis_row(
    quant: QuantType,
    row: &[u8],
    ncols: u32,
    out_scales: &mut [i8],
    out_weights: &mut [i8],
) -> Result<f32, TrellisError> {
    if !quant.is_trellis() {
        return Err(TrellisError::UnsupportedLayoutForType {
            quant,
            layout: LayoutTag::WidenedInt8,
        });
    }
    let expected = ffi_row_bytes(quant, ncols)?;
    if row.len() != expected {
        return Err(TrellisError::LengthMismatch {
            expected,
            actual: row.len(),
        });
    }
    let nsub = (ncols / KT_SUB_BLOCK_ELEMS) as usize;
    if out_scales.len() != nsub {
        return Err(TrellisError::LengthMismatch {
            expected: nsub,
            actual: out_scales.len(),
        });
    }
    if out_weights.len() != ncols as usize {
        return Err(TrellisError::LengthMismatch {
            expected: ncols as usize,
            actual: out_weights.len(),
        });
    }

    let lut = trellis_lut();
    let mut row_d = 0.0_f32;
    unsafe {
        wl_kt_unpack_row(
            quant.as_u32() as c_int,
            row.as_ptr(),
            ncols as usize,
            lut.iq3_mag.as_ptr(),
            lut.iq4_s8.as_ptr(),
            &mut row_d,
            out_scales.as_mut_ptr(),
            out_weights.as_mut_ptr(),
        );
    }
    Ok(row_d)
}

/// Reference float dequantization for one canonical trellis row (`kt_dequant_row_ref`).
pub fn dequant_row_ref(
    quant: QuantType,
    row: &[u8],
    ncols: u32,
    dst: &mut [f32],
) -> Result<(), TrellisError> {
    if !quant.is_trellis() {
        return Err(TrellisError::UnsupportedLayoutForType {
            quant,
            layout: LayoutTag::Canonical,
        });
    }
    let expected = ffi_row_bytes(quant, ncols)?;
    if row.len() != expected {
        return Err(TrellisError::LengthMismatch {
            expected,
            actual: row.len(),
        });
    }
    if dst.len() != ncols as usize {
        return Err(TrellisError::LengthMismatch {
            expected: ncols as usize,
            actual: dst.len(),
        });
    }
    let lut = trellis_lut();
    unsafe {
        wl_kt_dequant_row_ref(
            quant.as_u32() as c_int,
            row.as_ptr(),
            ncols as usize,
            lut.iq3_mag.as_ptr(),
            lut.iq4_s8.as_ptr(),
            dst.as_mut_ptr(),
        );
    }
    Ok(())
}

/// Runs `kt_dot32_scaled` across one trellis row against `q8` activations. Used by `wl-probe`.
pub fn dot_trellis_row_i8(
    quant: QuantType,
    row: &[u8],
    ncols: u32,
    q8: &[i8],
) -> Result<i64, TrellisError> {
    if !quant.is_trellis() {
        return Err(TrellisError::UnsupportedLayoutForType {
            quant,
            layout: LayoutTag::Canonical,
        });
    }
    let expected = ffi_row_bytes(quant, ncols)?;
    if row.len() != expected {
        return Err(TrellisError::LengthMismatch {
            expected,
            actual: row.len(),
        });
    }
    if q8.len() != ncols as usize {
        return Err(TrellisError::LengthMismatch {
            expected: ncols as usize,
            actual: q8.len(),
        });
    }
    let lut = trellis_lut();
    let dot = unsafe {
        wl_kt_dot_row_i8(
            quant.as_u32() as c_int,
            row.as_ptr(),
            ncols as usize,
            lut.iq3_mag.as_ptr(),
            lut.iq4_s8.as_ptr(),
            q8.as_ptr(),
        )
    };
    Ok(dot)
}

/// Lossless superblock stream header byte count for a trellis type.
const fn trellis_sub_header_bytes(quant: QuantType) -> usize {
    match quant {
        QuantType::Iq3Kt => 4,
        QuantType::Iq4Kt => 32,
        _ => 0,
    }
}

/// Transforms one canonical encoded row into `target` layout inside `dst`.
///
/// Reuses `scales_scratch` and `weights_scratch` when emitting `WidenedInt8` so matrix conversion
/// runs with zero inner-loop heap allocations.
pub fn transform_row_from_canonical(
    quant: QuantType,
    canonical_row: &[u8],
    ncols: u32,
    target: LayoutTag,
    dst: &mut [u8],
    scales_scratch: &mut [i8],
    weights_scratch: &mut [i8],
) -> Result<(), TrellisError> {
    let canon_len = ffi_row_bytes(quant, ncols)?;
    if canonical_row.len() != canon_len {
        return Err(TrellisError::LengthMismatch {
            expected: canon_len,
            actual: canonical_row.len(),
        });
    }
    let dst_len = target_row_bytes(quant, ncols, target)?;
    if dst.len() != dst_len {
        return Err(TrellisError::LengthMismatch {
            expected: dst_len,
            actual: dst.len(),
        });
    }

    if !quant.is_trellis() || target == LayoutTag::Canonical {
        dst.copy_from_slice(canonical_row);
        return Ok(());
    }

    match target {
        LayoutTag::Canonical => unreachable_or_copy(canonical_row, dst),
        LayoutTag::SimdYmm256 => {
            permute_row_to_ymm256(quant, canonical_row, ncols, dst);
        }
        LayoutTag::Warp32 => {
            permute_row_to_warp32(quant, canonical_row, ncols, dst);
        }
        LayoutTag::WidenedInt8 => {
            let row_d =
                unpack_trellis_row(quant, canonical_row, ncols, scales_scratch, weights_scratch)?;
            let nsub = scales_scratch.len();
            dst[..4].copy_from_slice(&row_d.to_le_bytes());
            for (dst_b, &src_i8) in dst[4..4 + nsub].iter_mut().zip(scales_scratch.iter()) {
                *dst_b = src_i8 as u8;
            }
            for (dst_b, &src_i8) in dst[4 + nsub..].iter_mut().zip(weights_scratch.iter()) {
                *dst_b = src_i8 as u8;
            }
        }
    }
    Ok(())
}

fn unreachable_or_copy(src: &[u8], dst: &mut [u8]) {
    dst.copy_from_slice(src);
}

/// Restores a `Canonical`, `SimdYmm256`, or `Warp32` row back to `Canonical` bytes.
pub fn unpermute_row_to_canonical(
    quant: QuantType,
    layout: LayoutTag,
    encoded_row: &[u8],
    ncols: u32,
    canonical_dst: &mut [u8],
) -> Result<(), TrellisError> {
    let canon_len = ffi_row_bytes(quant, ncols)?;
    if encoded_row.len() != canon_len {
        return Err(TrellisError::LengthMismatch {
            expected: canon_len,
            actual: encoded_row.len(),
        });
    }
    if canonical_dst.len() != canon_len {
        return Err(TrellisError::LengthMismatch {
            expected: canon_len,
            actual: canonical_dst.len(),
        });
    }
    if !quant.is_trellis() || layout == LayoutTag::Canonical {
        canonical_dst.copy_from_slice(encoded_row);
        return Ok(());
    }
    match layout {
        LayoutTag::Canonical => canonical_dst.copy_from_slice(encoded_row),
        LayoutTag::SimdYmm256 => {
            unpermute_ymm256_to_canonical(quant, encoded_row, ncols, canonical_dst)
        }
        LayoutTag::Warp32 => {
            unpermute_warp32_to_canonical(quant, encoded_row, ncols, canonical_dst)
        }
        LayoutTag::WidenedInt8 => {
            return Err(TrellisError::UnsupportedLayoutForType { quant, layout });
        }
    }
    Ok(())
}

/// Computes Pass A's canonical FNV-1a-64 digest for one row currently stored in `layout`.
///
/// Guarantees that `SimdYmm256`, `Warp32`, and `WidenedInt8` reproduce the exact canonical digest.
pub fn hash_row_in_layout(
    quant: QuantType,
    layout: LayoutTag,
    row_bytes: &[u8],
    ncols: u32,
    canonical_scratch: &mut [u8],
) -> Result<u64, TrellisError> {
    let expected = target_row_bytes(quant, ncols, layout)?;
    if row_bytes.len() != expected {
        return Err(TrellisError::LengthMismatch {
            expected,
            actual: row_bytes.len(),
        });
    }
    if !quant.is_trellis() {
        return hash_canonical_row(quant, row_bytes, ncols);
    }

    match layout {
        LayoutTag::Canonical => hash_canonical_row(quant, row_bytes, ncols),
        LayoutTag::SimdYmm256 | LayoutTag::Warp32 => {
            if canonical_scratch.len() != expected {
                return Err(TrellisError::LengthMismatch {
                    expected,
                    actual: canonical_scratch.len(),
                });
            }
            unpermute_row_to_canonical(quant, layout, row_bytes, ncols, canonical_scratch)?;
            hash_canonical_row(quant, canonical_scratch, ncols)
        }
        LayoutTag::WidenedInt8 => Ok(hash_widened_int8_row(quant, row_bytes, ncols)),
    }
}

/// Transforms an entire matrix (`nrows * src_row_bytes`) from canonical into `target` layout.
pub fn transform_matrix_from_canonical(
    quant: QuantType,
    canonical_matrix: &[u8],
    ncols: u32,
    nrows: u32,
    target: LayoutTag,
    dst_matrix: &mut [u8],
) -> Result<(), TrellisError> {
    let src_rb = ffi_row_bytes(quant, ncols)?;
    let dst_rb = target_row_bytes(quant, ncols, target)?;
    let nrows_usize = usize::try_from(nrows)
        .map_err(|_| TrellisError::Core(CoreError::ArithmeticOverflow("nrows usize")))?;
    let expected_src = src_rb.checked_mul(nrows_usize).ok_or(TrellisError::Core(
        CoreError::ArithmeticOverflow("src matrix size"),
    ))?;
    let expected_dst = dst_rb.checked_mul(nrows_usize).ok_or(TrellisError::Core(
        CoreError::ArithmeticOverflow("dst matrix size"),
    ))?;
    if canonical_matrix.len() != expected_src {
        return Err(TrellisError::LengthMismatch {
            expected: expected_src,
            actual: canonical_matrix.len(),
        });
    }
    if dst_matrix.len() != expected_dst {
        return Err(TrellisError::LengthMismatch {
            expected: expected_dst,
            actual: dst_matrix.len(),
        });
    }
    if !quant.is_trellis() || target == LayoutTag::Canonical {
        dst_matrix.copy_from_slice(canonical_matrix);
        return Ok(());
    }

    let nsub = (ncols / KT_SUB_BLOCK_ELEMS) as usize;
    let mut scales_scratch = vec![0_i8; nsub];
    let mut weights_scratch = vec![0_i8; ncols as usize];
    for r in 0..(nrows as usize) {
        let src_row = &canonical_matrix[r * src_rb..(r + 1) * src_rb];
        let dst_row = &mut dst_matrix[r * dst_rb..(r + 1) * dst_rb];
        transform_row_from_canonical(
            quant,
            src_row,
            ncols,
            target,
            dst_row,
            &mut scales_scratch,
            &mut weights_scratch,
        )?;
    }
    Ok(())
}

/// Folds every row digest of one matrix plus returns the deterministic `anchor_row` digest.
pub fn hash_matrix_in_layout(
    quant: QuantType,
    layout: LayoutTag,
    matrix: &[u8],
    ncols: u32,
    nrows: u32,
    anchor_row_idx: u32,
) -> Result<(u64, u64), TrellisError> {
    let rb = target_row_bytes(quant, ncols, layout)?;
    let nrows_usize = usize::try_from(nrows)
        .map_err(|_| TrellisError::Core(CoreError::ArithmeticOverflow("nrows usize")))?;
    let expected =
        rb.checked_mul(nrows_usize)
            .ok_or(TrellisError::Core(CoreError::ArithmeticOverflow(
                "matrix size",
            )))?;
    if matrix.len() != expected {
        return Err(TrellisError::LengthMismatch {
            expected,
            actual: matrix.len(),
        });
    }
    let canon_rb = ffi_row_bytes(quant, ncols)?;
    let mut scratch = vec![0u8; canon_rb];

    let mut fold = FNV1A64_OFFSET_BASIS;
    let mut anchor_digest = 0u64;
    for r in 0..nrows {
        let off = (r as usize) * rb;
        let rh = hash_row_in_layout(quant, layout, &matrix[off..off + rb], ncols, &mut scratch)?;
        fold = (fold ^ rh).wrapping_mul(FNV1A64_PRIME);
        if r == anchor_row_idx {
            anchor_digest = rh;
        }
    }
    Ok((fold, anchor_digest))
}

/// Computes all full-matrix and anchor-row digests for one `(layer, expert)` record in `layout`.
pub fn hash_expert_record_in_layout(
    spec: &LayerSpec,
    expert: u32,
    layout: LayoutTag,
    record: &[u8],
) -> Result<ExpertDigest, TrellisError> {
    let g_bytes = usize::try_from(spec.matrix_layout_bytes(MatrixRole::Gate, layout)?)
        .map_err(|_| TrellisError::Core(CoreError::ArithmeticOverflow("gate bytes")))?;
    let u_bytes = usize::try_from(spec.matrix_layout_bytes(MatrixRole::Up, layout)?)
        .map_err(|_| TrellisError::Core(CoreError::ArithmeticOverflow("up bytes")))?;
    let d_bytes = usize::try_from(spec.matrix_layout_bytes(MatrixRole::Down, layout)?)
        .map_err(|_| TrellisError::Core(CoreError::ArithmeticOverflow("down bytes")))?;
    let expected = g_bytes
        .checked_add(u_bytes)
        .and_then(|s| s.checked_add(d_bytes))
        .ok_or(TrellisError::Core(CoreError::ArithmeticOverflow(
            "record size",
        )))?;
    if record.len() != expected {
        return Err(TrellisError::LengthMismatch {
            expected,
            actual: record.len(),
        });
    }

    let (gate_fnv64, anchor_gate_fnv64) = match spec.gate_type() {
        Some(gt) => hash_matrix_in_layout(
            gt,
            layout,
            &record[..g_bytes],
            spec.hidden_cols(),
            spec.ffn_rows(),
            anchor_row(spec.layer_id(), expert, spec.ffn_rows()),
        )?,
        None => (0, 0),
    };

    let (up_fnv64, anchor_up_fnv64) = hash_matrix_in_layout(
        spec.up_type(),
        layout,
        &record[g_bytes..g_bytes + u_bytes],
        spec.hidden_cols(),
        spec.ffn_rows(),
        anchor_row(spec.layer_id(), expert, spec.ffn_rows()),
    )?;

    let (down_fnv64, anchor_down_fnv64) = hash_matrix_in_layout(
        spec.down_type(),
        layout,
        &record[g_bytes + u_bytes..expected],
        spec.ffn_rows(),
        spec.hidden_cols(),
        anchor_row(spec.layer_id(), expert, spec.hidden_cols()),
    )?;

    Ok(ExpertDigest {
        gate_fnv64,
        up_fnv64,
        down_fnv64,
        anchor_gate_fnv64,
        anchor_up_fnv64,
        anchor_down_fnv64,
    })
}

pub fn target_row_bytes(
    quant: QuantType,
    ncols: u32,
    layout: LayoutTag,
) -> Result<usize, TrellisError> {
    let bytes = match layout {
        LayoutTag::Canonical | LayoutTag::SimdYmm256 | LayoutTag::Warp32 => {
            quant.row_bytes(ncols)?
        }
        LayoutTag::WidenedInt8 => quant.widened_int8_row_bytes(ncols)?,
    };
    usize::try_from(bytes)
        .map_err(|_| TrellisError::Core(CoreError::ArithmeticOverflow("target_row_bytes")))
}

fn fnv1a64_typed_bytes(quant: QuantType, row: &[u8]) -> u64 {
    let mut h = FNV1A64_OFFSET_BASIS;
    h = (h ^ u64::from(quant.as_u32() as u8)).wrapping_mul(FNV1A64_PRIME);
    for &b in row {
        h = (h ^ u64::from(b)).wrapping_mul(FNV1A64_PRIME);
    }
    h
}

/// Exact integer reproduction of `kt_fnv1a64_row` from `WidenedInt8` `[f32 row_d][scales][weights]`.
fn hash_widened_int8_row(quant: QuantType, row: &[u8], ncols: u32) -> u64 {
    let nsub = (ncols / KT_SUB_BLOCK_ELEMS) as usize;
    let scales = &row[4..4 + nsub];
    let weights = &row[4 + nsub..4 + nsub + ncols as usize];

    let mut h = FNV1A64_OFFSET_BASIS;
    h = (h ^ u64::from(quant.as_u32() as u8)).wrapping_mul(FNV1A64_PRIME);
    for &b in &row[..4] {
        h = (h ^ u64::from(b)).wrapping_mul(FNV1A64_PRIME);
    }
    let sub = KT_SUB_BLOCK_ELEMS as usize;
    for (ib, &sc) in scales.iter().enumerate() {
        h = (h ^ u64::from(sc)).wrapping_mul(FNV1A64_PRIME);
        let base = ib * sub;
        for &wb in &weights[base..base + sub] {
            h = (h ^ u64::from(wb)).wrapping_mul(FNV1A64_PRIME);
        }
    }
    h
}

// SoA YMM256 layout: [row_d (4 B)][all nb hdrs (nb * hdr B)][all nb ql (nb * 64 B)][all nb qh (nb * 32 B)]
fn permute_row_to_ymm256(quant: QuantType, src: &[u8], ncols: u32, dst: &mut [u8]) {
    let nb = (ncols / 256) as usize;
    let bbytes = quant.block_bytes() as usize;
    let hdr = trellis_sub_header_bytes(quant);
    dst[..4].copy_from_slice(&src[..4]);

    let hdr_base = 4;
    let ql_base = hdr_base + nb * hdr;
    let qh_base = ql_base + nb * 64;

    for kb in 0..nb {
        let sb = &src[4 + kb * bbytes..4 + (kb + 1) * bbytes];
        dst[hdr_base + kb * hdr..hdr_base + (kb + 1) * hdr].copy_from_slice(&sb[..hdr]);
        dst[ql_base + kb * 64..ql_base + (kb + 1) * 64].copy_from_slice(&sb[hdr..hdr + 64]);
        dst[qh_base + kb * 32..qh_base + (kb + 1) * 32].copy_from_slice(&sb[hdr + 64..hdr + 96]);
    }
}

fn unpermute_ymm256_to_canonical(quant: QuantType, src: &[u8], ncols: u32, dst: &mut [u8]) {
    let nb = (ncols / 256) as usize;
    let bbytes = quant.block_bytes() as usize;
    let hdr = trellis_sub_header_bytes(quant);
    dst[..4].copy_from_slice(&src[..4]);

    let hdr_base = 4;
    let ql_base = hdr_base + nb * hdr;
    let qh_base = ql_base + nb * 64;

    for kb in 0..nb {
        let sb = &mut dst[4 + kb * bbytes..4 + (kb + 1) * bbytes];
        sb[..hdr].copy_from_slice(&src[hdr_base + kb * hdr..hdr_base + (kb + 1) * hdr]);
        sb[hdr..hdr + 64].copy_from_slice(&src[ql_base + kb * 64..ql_base + (kb + 1) * 64]);
        sb[hdr + 64..hdr + 96].copy_from_slice(&src[qh_base + kb * 32..qh_base + (kb + 1) * 32]);
    }
}

// Warp-coalesced 32-bit lane layout: [row_d (4 B)][all nb qh (nb * 32 B)][ql lane words across nb superblocks][all nb hdrs]
fn permute_row_to_warp32(quant: QuantType, src: &[u8], ncols: u32, dst: &mut [u8]) {
    let nb = (ncols / 256) as usize;
    let bbytes = quant.block_bytes() as usize;
    let hdr = trellis_sub_header_bytes(quant);
    dst[..4].copy_from_slice(&src[..4]);

    let qh_base = 4;
    let ql_base = qh_base + nb * 32;
    let hdr_base = ql_base + nb * 64;

    for kb in 0..nb {
        let sb = &src[4 + kb * bbytes..4 + (kb + 1) * bbytes];
        dst[qh_base + kb * 32..qh_base + (kb + 1) * 32].copy_from_slice(&sb[hdr + 64..hdr + 96]);
        dst[hdr_base + kb * hdr..hdr_base + (kb + 1) * hdr].copy_from_slice(&sb[..hdr]);
        // Group 64 ql bytes into 16 4-byte lanes striped across superblocks for coalesced 32-bit warp loads
        for lane in 0..16 {
            let src_off = hdr + lane * 4;
            let dst_off = ql_base + (lane * nb + kb) * 4;
            dst[dst_off..dst_off + 4].copy_from_slice(&sb[src_off..src_off + 4]);
        }
    }
}

fn unpermute_warp32_to_canonical(quant: QuantType, src: &[u8], ncols: u32, dst: &mut [u8]) {
    let nb = (ncols / 256) as usize;
    let bbytes = quant.block_bytes() as usize;
    let hdr = trellis_sub_header_bytes(quant);
    dst[..4].copy_from_slice(&src[..4]);

    let qh_base = 4;
    let ql_base = qh_base + nb * 32;
    let hdr_base = ql_base + nb * 64;

    for kb in 0..nb {
        let sb = &mut dst[4 + kb * bbytes..4 + (kb + 1) * bbytes];
        sb[hdr + 64..hdr + 96].copy_from_slice(&src[qh_base + kb * 32..qh_base + (kb + 1) * 32]);
        sb[..hdr].copy_from_slice(&src[hdr_base + kb * hdr..hdr_base + (kb + 1) * hdr]);
        for lane in 0..16 {
            let dst_off = hdr + lane * 4;
            let src_off = ql_base + (lane * nb + kb) * 4;
            sb[dst_off..dst_off + 4].copy_from_slice(&src[src_off..src_off + 4]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_trellis_row(
        quant: QuantType,
        ncols: u32,
        seed: u8,
    ) -> Result<Vec<u8>, TrellisError> {
        let rb = ffi_row_bytes(quant, ncols)?;
        let mut row = vec![0u8; rb];
        row[..4].copy_from_slice(&0.0125_f32.to_le_bytes());
        for (i, b) in row[4..].iter_mut().enumerate() {
            *b = seed.wrapping_add(((i.wrapping_mul(37)) ^ (i >> 3)) as u8);
        }
        Ok(row)
    }

    #[test]
    fn ffi_row_bytes_and_dequant_work_for_iq3_and_iq4() -> Result<(), TrellisError> {
        for quant in [QuantType::Iq3Kt, QuantType::Iq4Kt] {
            let ncols = 512_u32;
            let row = synthetic_trellis_row(quant, ncols, 19)?;
            let mut fdst = vec![0.0_f32; ncols as usize];
            dequant_row_ref(quant, &row, ncols, &mut fdst)?;
            assert!(fdst.iter().all(|v| v.is_finite()));
            assert!(fdst.iter().any(|&v| v != 0.0));

            let q8: Vec<i8> = (0..ncols).map(|i| ((i % 63) as i8) - 31).collect();
            let dot = dot_trellis_row_i8(quant, &row, ncols, &q8)?;
            assert_ne!(dot, 0);
        }
        Ok(())
    }

    #[test]
    fn all_layouts_reproduce_identical_canonical_fnv1a64_digest() -> Result<(), TrellisError> {
        for (quant, ncols, seed) in [
            (QuantType::Iq3Kt, 512_u32, 7_u8),
            (QuantType::Iq4Kt, 768_u32, 113_u8),
        ] {
            let canon = synthetic_trellis_row(quant, ncols, seed)?;
            let expected_hash = hash_canonical_row(quant, &canon, ncols)?;
            let mut scratch = vec![0u8; canon.len()];

            for layout in [
                LayoutTag::Canonical,
                LayoutTag::SimdYmm256,
                LayoutTag::Warp32,
                LayoutTag::WidenedInt8,
            ] {
                let dst_len = target_row_bytes(quant, ncols, layout)?;
                let mut dst = vec![0u8; dst_len];
                let mut scales = vec![0_i8; (ncols / KT_SUB_BLOCK_ELEMS) as usize];
                let mut weights = vec![0_i8; ncols as usize];
                transform_row_from_canonical(
                    quant,
                    &canon,
                    ncols,
                    layout,
                    &mut dst,
                    &mut scales,
                    &mut weights,
                )?;
                let got_hash = hash_row_in_layout(quant, layout, &dst, ncols, &mut scratch)?;
                assert_eq!(got_hash, expected_hash);

                // Flipping 1 bit in the target representation must alter the digest.
                dst[dst_len / 2] ^= 0x01;
                let flipped_hash = hash_row_in_layout(quant, layout, &dst, ncols, &mut scratch)?;
                assert_ne!(flipped_hash, expected_hash);
            }
        }
        Ok(())
    }
}
