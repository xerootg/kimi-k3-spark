//! Pure domain types, placement planning, probe bucketing, and widen math for `weight-link`.
//!
//! This crate has zero external dependencies, zero `serde`, zero file or network I/O,
//! and zero `unsafe` code.

pub mod plan;
pub mod quant;
pub mod widen;

use std::fmt;

pub use plan::{
    BucketedRates, HardwareRates, LayerPlacementSummary, PlacementConfig, PlacementPlan,
    ResidentEntry, TierBudgets, TierStats, WorkerAssignment, WorkerSpec, bucket_5pct,
    checked_align_up, is_valid_worker_name, plan_placement,
};
pub use quant::{
    ExpertDigest, FNV1A64_OFFSET_BASIS, FNV1A64_PRIME, KT_SUB_BLOCK_ELEMS, KernelLayout, LayerSpec,
    LayoutTag, MatrixRole, QuantType, TierKind, anchor_row, estimate_bytes_per_token,
    spot_check_indices,
};
pub use widen::{WidenCandidate, WidenDecision, evaluate_widen_tier};

/// Domain validation errors returned by `wl-core` constructors and planners.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    UnknownQuantType(u32),
    InvalidRowCols { quant: QuantType, ncols: u32 },
    InvalidDimension { field: &'static str, value: u32 },
    InvalidWorkerSpec { field: &'static str },
    InvalidRate { field: &'static str },
    DuplicateLayerId(u32),
    InvalidTraceLength { expected: usize, actual: usize },
    ArithmeticOverflow(&'static str),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownQuantType(id) => write!(f, "unknown ggml quantization type id {id}"),
            Self::InvalidRowCols { quant, ncols } => write!(
                f,
                "invalid column count {ncols} for {} (must be > 0 and divisible by {})",
                quant.name(),
                quant.block_elems()
            ),
            Self::InvalidDimension { field, value } => {
                write!(f, "invalid {field}: {value} (must be > 0)")
            }
            Self::InvalidWorkerSpec { field } => {
                write!(f, "invalid remote worker specification: {field}")
            }
            Self::InvalidRate { field } => {
                write!(
                    f,
                    "invalid hardware rate for {field} (must be finite and >= 0)"
                )
            }
            Self::DuplicateLayerId(layer_id) => {
                write!(f, "duplicate routed expert layer id {layer_id}")
            }
            Self::InvalidTraceLength { expected, actual } => {
                write!(
                    f,
                    "trace vector length {actual} does not match expected {expected}"
                )
            }
            Self::ArithmeticOverflow(op) => write!(f, "arithmetic overflow while computing {op}"),
        }
    }
}

impl std::error::Error for CoreError {}
