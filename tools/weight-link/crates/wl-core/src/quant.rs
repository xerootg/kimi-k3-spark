use crate::CoreError;

/// Canonical element block width for procedural `IQ3_KT` / `IQ4_KT` sub-blocks.
pub const KT_SUB_BLOCK_ELEMS: u32 = 32;

/// FNV-1a 64-bit initial offset basis matching `tools/glm53/kt_trellis.h`.
pub const FNV1A64_OFFSET_BASIS: u64 = 14_695_981_039_346_656_037;

/// FNV-1a 64-bit prime matching `tools/glm53/kt_trellis.h`.
pub const FNV1A64_PRIME: u64 = 1_099_511_628_211;

/// Supported ggml quantization formats recognized by `.k3obj` and `.k3lnk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum QuantType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    Iq1M = 29,
    Bf16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Mxfp4 = 39,
    Iq3Kt = 154,
    Iq4Kt = 155,
}

impl QuantType {
    /// Parses a numeric ggml tensor type identifier.
    pub const fn from_u32(id: u32) -> Result<Self, CoreError> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            29 => Ok(Self::Iq1M),
            30 => Ok(Self::Bf16),
            34 => Ok(Self::Tq1_0),
            35 => Ok(Self::Tq2_0),
            39 => Ok(Self::Mxfp4),
            154 => Ok(Self::Iq3Kt),
            155 => Ok(Self::Iq4Kt),
            _ => Err(CoreError::UnknownQuantType(id)),
        }
    }

    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq1S => "IQ1_S",
            Self::Iq4Nl => "IQ4_NL",
            Self::Iq3S => "IQ3_S",
            Self::Iq2S => "IQ2_S",
            Self::Iq4Xs => "IQ4_XS",
            Self::Iq1M => "IQ1_M",
            Self::Bf16 => "BF16",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::Mxfp4 => "MXFP4",
            Self::Iq3Kt => "IQ3_KT",
            Self::Iq4Kt => "IQ4_KT",
        }
    }

    pub const fn is_trellis(self) -> bool {
        matches!(self, Self::Iq3Kt | Self::Iq4Kt)
    }

    /// Number of scalar elements per encoded block or superblock.
    pub const fn block_elems(self) -> u32 {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::Iq4Nl
            | Self::Mxfp4 => 32,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Iq1M
            | Self::Tq1_0
            | Self::Tq2_0
            | Self::Iq3Kt
            | Self::Iq4Kt => 256,
        }
    }

    /// Payload bytes per block (excluding any leading per-row header).
    pub const fn block_bytes(self) -> u64 {
        match self {
            Self::F32 | Self::Q8K => match self {
                Self::F32 => 4,
                Self::Q8K => 292,
                _ => 0,
            },
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K | Self::Iq3S => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq2Xxs | Self::Tq2_0 => 66,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq1S => 50,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
            Self::Iq1M => 56,
            Self::Tq1_0 => 54,
            Self::Mxfp4 => 17,
            Self::Iq3Kt => 100,
            Self::Iq4Kt => 128,
        }
    }

    /// Leading per-row header bytes (`row_d` fp32 for trellis rows, `0` otherwise).
    pub const fn row_header_bytes(self) -> u64 {
        if self.is_trellis() { 4 } else { 0 }
    }

    /// Canonical byte size of a single row of `ncols` elements.
    pub const fn row_bytes(self, ncols: u32) -> Result<u64, CoreError> {
        let be = self.block_elems();
        if ncols == 0 || !ncols.is_multiple_of(be) {
            return Err(CoreError::InvalidRowCols { quant: self, ncols });
        }
        let nblocks = (ncols / be) as u64;
        Ok(self.row_header_bytes() + nblocks * self.block_bytes())
    }

    /// Pre-decoded `int8 + scale` byte size for a row of `ncols` elements when widened.
    /// Non-trellis types stay canonical and return `row_bytes(ncols)`.
    pub const fn widened_int8_row_bytes(self, ncols: u32) -> Result<u64, CoreError> {
        if !self.is_trellis() {
            return self.row_bytes(ncols);
        }
        let be = self.block_elems();
        if ncols == 0 || !ncols.is_multiple_of(be) {
            return Err(CoreError::InvalidRowCols { quant: self, ncols });
        }
        let n_sub = (ncols / KT_SUB_BLOCK_ELEMS) as u64;
        Ok(4 + n_sub + (ncols as u64))
    }
}

/// Role of a matrix inside a single routed MoE expert record (`gate | up | down`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixRole {
    Gate,
    Up,
    Down,
}

/// Physical storage tier where a linked expert record resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TierKind {
    DeviceBank = 0,
    HostBank = 1,
    RemoteWorker = 2,
    LocalNvme = 3,
}

impl TierKind {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::DeviceBank),
            1 => Some(Self::HostBank),
            2 => Some(Self::RemoteWorker),
            3 => Some(Self::LocalNvme),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::DeviceBank => "device-bank",
            Self::HostBank => "host-bank",
            Self::RemoteWorker => "remote-worker",
            Self::LocalNvme => "local-nvme",
        }
    }
}

/// Lossless record byte layout written into `.k3lnk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LayoutTag {
    Canonical = 0,
    SimdYmm256 = 1,
    Warp32 = 2,
    WidenedInt8 = 3,
}

impl LayoutTag {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Canonical),
            1 => Some(Self::SimdYmm256),
            2 => Some(Self::Warp32),
            3 => Some(Self::WidenedInt8),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::SimdYmm256 => "ymm256",
            Self::Warp32 => "warp32",
            Self::WidenedInt8 => "widened-int8",
        }
    }
}

/// Target kernel superblock lane ordering requested for local device/host tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum KernelLayout {
    Canonical = 0,
    Ymm256 = 1,
    Warp32 = 2,
}

impl KernelLayout {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Canonical),
            1 => Some(Self::Ymm256),
            2 => Some(Self::Warp32),
            _ => None,
        }
    }

    pub const fn as_layout_tag(self) -> LayoutTag {
        match self {
            Self::Canonical => LayoutTag::Canonical,
            Self::Ymm256 => LayoutTag::SimdYmm256,
            Self::Warp32 => LayoutTag::Warp32,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Canonical => "canonical",
            Self::Ymm256 => "ymm256",
            Self::Warp32 => "warp32",
        }
    }
}

/// Validated shape and unpadded byte sizes for one routed expert layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSpec {
    layer_id: u32,
    gate_type: Option<QuantType>,
    up_type: QuantType,
    down_type: QuantType,
    hidden_cols: u32,
    ffn_rows: u32,
    gate_bytes: u64,
    up_bytes: u64,
    down_bytes: u64,
    canonical_record_bytes: u64,
    widened_record_bytes: u64,
}

impl LayerSpec {
    /// Constructs a validated `LayerSpec` from quantization types and matrix dimensions.
    pub fn new(
        layer_id: u32,
        gate_type: Option<QuantType>,
        up_type: QuantType,
        down_type: QuantType,
        hidden_cols: u32,
        ffn_rows: u32,
    ) -> Result<Self, CoreError> {
        if hidden_cols == 0 {
            return Err(CoreError::InvalidDimension {
                field: "hidden_cols",
                value: hidden_cols,
            });
        }
        if ffn_rows == 0 {
            return Err(CoreError::InvalidDimension {
                field: "ffn_rows",
                value: ffn_rows,
            });
        }

        let gate_row_bytes = match gate_type {
            Some(gt) => gt.row_bytes(hidden_cols)?,
            None => 0,
        };
        let up_row_bytes = up_type.row_bytes(hidden_cols)?;
        let down_row_bytes = down_type.row_bytes(ffn_rows)?;

        let gate_bytes = gate_row_bytes
            .checked_mul(u64::from(ffn_rows))
            .ok_or(CoreError::ArithmeticOverflow("gate_bytes"))?;
        let up_bytes = up_row_bytes
            .checked_mul(u64::from(ffn_rows))
            .ok_or(CoreError::ArithmeticOverflow("up_bytes"))?;
        let down_bytes = down_row_bytes
            .checked_mul(u64::from(hidden_cols))
            .ok_or(CoreError::ArithmeticOverflow("down_bytes"))?;

        let canonical_record_bytes = gate_bytes
            .checked_add(up_bytes)
            .and_then(|v| v.checked_add(down_bytes))
            .ok_or(CoreError::ArithmeticOverflow("canonical_record_bytes"))?;

        let gate_w = match gate_type {
            Some(gt) => gt
                .widened_int8_row_bytes(hidden_cols)?
                .checked_mul(u64::from(ffn_rows))
                .ok_or(CoreError::ArithmeticOverflow("gate_widened_bytes"))?,
            None => 0,
        };
        let up_w = up_type
            .widened_int8_row_bytes(hidden_cols)?
            .checked_mul(u64::from(ffn_rows))
            .ok_or(CoreError::ArithmeticOverflow("up_widened_bytes"))?;
        let down_w = down_type
            .widened_int8_row_bytes(ffn_rows)?
            .checked_mul(u64::from(hidden_cols))
            .ok_or(CoreError::ArithmeticOverflow("down_widened_bytes"))?;

        let widened_record_bytes = gate_w
            .checked_add(up_w)
            .and_then(|v| v.checked_add(down_w))
            .ok_or(CoreError::ArithmeticOverflow("widened_record_bytes"))?;

        Ok(Self {
            layer_id,
            gate_type,
            up_type,
            down_type,
            hidden_cols,
            ffn_rows,
            gate_bytes,
            up_bytes,
            down_bytes,
            canonical_record_bytes,
            widened_record_bytes,
        })
    }

    pub const fn layer_id(&self) -> u32 {
        self.layer_id
    }

    pub const fn gate_type(&self) -> Option<QuantType> {
        self.gate_type
    }

    pub const fn up_type(&self) -> QuantType {
        self.up_type
    }

    pub const fn down_type(&self) -> QuantType {
        self.down_type
    }

    pub const fn hidden_cols(&self) -> u32 {
        self.hidden_cols
    }

    pub const fn ffn_rows(&self) -> u32 {
        self.ffn_rows
    }

    pub const fn gate_bytes(&self) -> u64 {
        self.gate_bytes
    }

    pub const fn up_bytes(&self) -> u64 {
        self.up_bytes
    }

    pub const fn down_bytes(&self) -> u64 {
        self.down_bytes
    }

    pub const fn canonical_record_bytes(&self) -> u64 {
        self.canonical_record_bytes
    }

    pub const fn widened_record_bytes(&self) -> u64 {
        self.widened_record_bytes
    }

    pub const fn has_trellis(&self) -> bool {
        let g = match self.gate_type {
            Some(t) => t.is_trellis(),
            None => false,
        };
        g || self.up_type.is_trellis() || self.down_type.is_trellis()
    }

    pub const fn can_widen(&self) -> bool {
        self.widened_record_bytes > self.canonical_record_bytes
    }

    pub const fn matrix_type(&self, role: MatrixRole) -> Option<QuantType> {
        match role {
            MatrixRole::Gate => self.gate_type,
            MatrixRole::Up => Some(self.up_type),
            MatrixRole::Down => Some(self.down_type),
        }
    }

    pub const fn matrix_cols(&self, role: MatrixRole) -> u32 {
        match role {
            MatrixRole::Gate | MatrixRole::Up => self.hidden_cols,
            MatrixRole::Down => self.ffn_rows,
        }
    }

    pub const fn matrix_rows(&self, role: MatrixRole) -> u32 {
        match role {
            MatrixRole::Gate | MatrixRole::Up => self.ffn_rows,
            MatrixRole::Down => self.hidden_cols,
        }
    }

    pub const fn matrix_canonical_bytes(&self, role: MatrixRole) -> u64 {
        match role {
            MatrixRole::Gate => self.gate_bytes,
            MatrixRole::Up => self.up_bytes,
            MatrixRole::Down => self.down_bytes,
        }
    }

    /// Returns the encoded byte size of a single matrix slice (`gate`, `up`, or `down`) under `layout`.
    pub fn matrix_layout_bytes(
        &self,
        role: MatrixRole,
        layout: LayoutTag,
    ) -> Result<u64, CoreError> {
        let Some(ty) = self.matrix_type(role) else {
            return Ok(0);
        };
        let cols = self.matrix_cols(role);
        let rows = u64::from(self.matrix_rows(role));
        let row_bytes = match layout {
            LayoutTag::Canonical | LayoutTag::SimdYmm256 | LayoutTag::Warp32 => {
                ty.row_bytes(cols)?
            }
            LayoutTag::WidenedInt8 => ty.widened_int8_row_bytes(cols)?,
        };
        row_bytes
            .checked_mul(rows)
            .ok_or(CoreError::ArithmeticOverflow("matrix_layout_bytes"))
    }

    /// Returns the record byte size under `layout`, permuting trellis superblocks only when
    /// `layout` requires it while leaving non-trellis matrices canonical.
    pub const fn record_bytes_for_layout(&self, layout: LayoutTag) -> u64 {
        match layout {
            LayoutTag::WidenedInt8 => self.widened_record_bytes,
            LayoutTag::Canonical | LayoutTag::SimdYmm256 | LayoutTag::Warp32 => {
                self.canonical_record_bytes
            }
        }
    }
}

/// Deterministic FNV-1a-64 full-matrix and anchor-row digests computed in Pass A.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExpertDigest {
    pub gate_fnv64: u64,
    pub up_fnv64: u64,
    pub down_fnv64: u64,
    pub anchor_gate_fnv64: u64,
    pub anchor_up_fnv64: u64,
    pub anchor_down_fnv64: u64,
}

/// Deterministic anchor row index used by `< 1 ms` warm-boot spot verification.
pub const fn anchor_row(layer_id: u32, expert: u32, nrows: u32) -> u32 {
    if nrows == 0 {
        return 0;
    }
    ((layer_id.wrapping_mul(131)).wrapping_add(expert.wrapping_mul(17))) % nrows
}

/// Estimates per-token decoded bytes read (`spine + sum_layers(top_k * canonical_record_bytes)`).
pub fn estimate_bytes_per_token(layers: &[LayerSpec], top_k: u32, spine_bytes: u64) -> u64 {
    let experts: u64 = layers
        .iter()
        .map(|l| l.canonical_record_bytes.saturating_mul(u64::from(top_k)))
        .fold(0u64, u64::saturating_add);
    spine_bytes.saturating_add(experts)
}

/// Selects up to `max_samples` distinct expert indices using SplitMix64 without replacement.
pub fn spot_check_indices(seed: u64, total_experts: usize, max_samples: usize) -> Vec<usize> {
    let target = total_experts.min(max_samples);
    if target == 0 {
        return Vec::new();
    }
    if target == total_experts {
        return (0..total_experts).collect();
    }

    let mut chosen = Vec::with_capacity(target);
    let mut state = seed ^ (total_experts as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    while chosen.len() < target {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let idx = (z as usize) % total_experts;
        if !chosen.contains(&idx) {
            chosen.push(idx);
        }
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trellis_and_kquant_row_sizes_match_spec() -> Result<(), CoreError> {
        let iq3 = QuantType::from_u32(154)?;
        let iq4 = QuantType::from_u32(155)?;
        assert_eq!(iq3.row_bytes(4096)?, 4 + 16 * 100);
        assert_eq!(iq4.row_bytes(2048)?, 4 + 8 * 128);
        assert_eq!(QuantType::Q4K.row_bytes(4096)?, 16 * 144);
        assert_eq!(iq3.widened_int8_row_bytes(4096)?, 4 + 128 + 4096);

        let split = LayerSpec::new(5, Some(iq3), iq3, iq4, 4096, 2048)?;
        assert_eq!(split.canonical_record_bytes(), 10_780_672);

        let uniform = LayerSpec::new(5, Some(iq3), iq3, iq3, 4096, 2048)?;
        assert_eq!(uniform.canonical_record_bytes(), 9_863_168);

        let full4 = LayerSpec::new(5, Some(iq4), iq4, iq4, 4096, 2048)?;
        assert_eq!(full4.canonical_record_bytes(), 12_615_680);

        let gateless = LayerSpec::new(7, None, iq3, iq4, 4096, 2048)?;
        assert_eq!(gateless.gate_bytes(), 0);
        assert_eq!(
            gateless.canonical_record_bytes(),
            split.up_bytes() + split.down_bytes()
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_quant_and_unaligned_cols() {
        assert_eq!(
            QuantType::from_u32(999),
            Err(CoreError::UnknownQuantType(999))
        );
        assert_eq!(
            QuantType::Iq3Kt.row_bytes(300),
            Err(CoreError::InvalidRowCols {
                quant: QuantType::Iq3Kt,
                ncols: 300
            })
        );
    }

    #[test]
    fn spot_check_indices_are_unique_and_deterministic() {
        let a = spot_check_indices(0x1234_5678_9ABC_DEF0, 12_096, 64);
        let b = spot_check_indices(0x1234_5678_9ABC_DEF0, 12_096, 64);
        assert_eq!(a, b);
        assert_eq!(a.len(), 64);
        for (i, &x) in a.iter().enumerate() {
            assert!(x < 12_096);
            assert!(!a[i + 1..].contains(&x));
        }

        let small = spot_check_indices(42, 10, 64);
        assert_eq!(small, (0..10).collect::<Vec<_>>());
    }
}
