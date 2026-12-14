//! Persistence, binary codecs, atomic link-cache management, and verification for `weight-link`.

pub mod binary;
pub mod f53q;
pub mod gguf;
pub mod k3lnk;
pub mod k3obj;
pub mod probe_cache;
pub mod trace;

use std::fmt;
use std::io;

use wl_core::{CoreError, TierKind};
use wl_trellis::TrellisError;

pub use f53q::{WorkerBundlePaths, WorkerMirrorConfig};
pub use gguf::{
    DiscoveredLayer, DiscoveredModel, ShardTensorSlice, discover_gguf_model, resolve_shards,
};
pub use k3lnk::{
    K3LNK_MAGIC, K3LnkFile, K3LnkHeader, K3LnkInspector, LinkOutcome, LinkRequest, LinkSummary,
    VerifyReport, compute_link_key, hex_32, link_k3obj_to_k3lnk, verify_k3lnk,
};
pub use k3obj::{
    K3OBJ_MAGIC, K3ObjFile, K3ObjHeader, K3ObjInspector, PackSummary, pack_gguf_to_k3obj,
};
pub use probe_cache::{
    ProbeSnapshot, SerializableRates, WorkerRttSample, load_probe_snapshot, save_probe_snapshot,
};
pub use trace::{TraceSummary, parse_routing_trace};

/// Errors produced by GGUF parsing, trace ingestion, store linking, or integrity verification.
#[derive(Debug)]
pub enum FormatError {
    Io(io::Error),
    Core(CoreError),
    Trellis(TrellisError),
    InvalidFormat(String),
    IntegrityMismatch {
        layer_id: u32,
        expert: u32,
        tier: TierKind,
        detail: &'static str,
    },
    CorruptHeader {
        expected: [u8; 32],
        actual: [u8; 32],
        detail: &'static str,
    },
}

impl From<io::Error> for FormatError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<CoreError> for FormatError {
    fn from(value: CoreError) -> Self {
        Self::Core(value)
    }
}

impl From<TrellisError> for FormatError {
    fn from(value: TrellisError) -> Self {
        Self::Trellis(value)
    }
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Core(err) => err.fmt(f),
            Self::Trellis(err) => err.fmt(f),
            Self::InvalidFormat(msg) => write!(f, "invalid binary format: {msg}"),
            Self::IntegrityMismatch {
                layer_id,
                expert,
                tier,
                detail,
            } => write!(
                f,
                "integrity check failed for layer {layer_id} expert {expert} in {}: {detail}",
                tier.name()
            ),
            Self::CorruptHeader {
                expected,
                actual,
                detail,
            } => write!(
                f,
                "header validation failed ({detail}): expected {}, got {}",
                hex_32(expected),
                hex_32(actual)
            ),
        }
    }
}

impl std::error::Error for FormatError {}
