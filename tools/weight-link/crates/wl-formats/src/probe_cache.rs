use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use wl_core::HardwareRates;

use crate::FormatError;
use crate::binary::{TempFileGuard, sync_dir};

const MAX_PROBE_JSON_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializableRates {
    pub device_bus_gb_s: f64,
    pub host_seq_gb_s: f64,
    pub host_gather_gb_s: f64,
    pub nvme_rand_gb_s: f64,
    pub iq3_single_gb_s: f64,
    pub iq3_all_gb_s: f64,
    pub iq4_single_gb_s: f64,
    pub iq4_all_gb_s: f64,
}

impl From<&HardwareRates> for SerializableRates {
    fn from(r: &HardwareRates) -> Self {
        Self {
            device_bus_gb_s: r.device_bus_gb_s,
            host_seq_gb_s: r.host_seq_gb_s,
            host_gather_gb_s: r.host_gather_gb_s,
            nvme_rand_gb_s: r.nvme_rand_gb_s,
            iq3_single_gb_s: r.iq3_single_gb_s,
            iq3_all_gb_s: r.iq3_all_gb_s,
            iq4_single_gb_s: r.iq4_single_gb_s,
            iq4_all_gb_s: r.iq4_all_gb_s,
        }
    }
}

impl From<&SerializableRates> for HardwareRates {
    fn from(r: &SerializableRates) -> Self {
        Self {
            device_bus_gb_s: r.device_bus_gb_s,
            host_seq_gb_s: r.host_seq_gb_s,
            host_gather_gb_s: r.host_gather_gb_s,
            nvme_rand_gb_s: r.nvme_rand_gb_s,
            iq3_single_gb_s: r.iq3_single_gb_s,
            iq3_all_gb_s: r.iq3_all_gb_s,
            iq4_single_gb_s: r.iq4_single_gb_s,
            iq4_all_gb_s: r.iq4_all_gb_s,
        }
    }
}

/// Snapshot persisted in `<cache_dir>/hw_probe_<fp16>.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeSnapshot {
    pub fingerprint_hex: String,
    pub cache_hit: bool,
    pub os_arch: String,
    pub kernel_release: String,
    pub logical_cpus: usize,
    pub mem_total_gib: u64,
    pub probe_ms: u64,
    pub rates: SerializableRates,
}

/// Sampled TCP connect latency for a configured worker socket.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerRttSample {
    pub name: String,
    pub endpoint: String,
    pub connect_us: Option<u64>,
}

/// Loads a cached hardware probe snapshot if present, bounded, valid JSON, and matching `expected_fp`.
pub fn load_probe_snapshot(path: &Path, expected_fp: &str) -> Option<ProbeSnapshot> {
    if !path.is_file() {
        return None;
    }
    let meta = fs::metadata(path).ok()?;
    if meta.len() > MAX_PROBE_JSON_BYTES as u64 {
        return None;
    }
    let bytes = fs::read(path).ok()?;
    let snap: ProbeSnapshot = serde_json::from_slice(&bytes).ok()?;
    if snap.fingerprint_hex != expected_fp {
        return None;
    }
    HardwareRates::from(&snap.rates).validate().ok()?;
    Some(snap)
}

/// Persists a hardware probe snapshot atomically with `fsync`.
pub fn save_probe_snapshot(path: &Path, snap: &ProbeSnapshot) -> Result<(), FormatError> {
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("probe.json");
    let tmp = path.with_file_name(format!("{name}.tmp.{pid}"));
    let mut guard = TempFileGuard::new(tmp.clone());
    let payload = serde_json::to_vec_pretty(snap)
        .map_err(|err| FormatError::InvalidFormat(format!("serialize probe JSON: {err}")))?;
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp)?;
    f.write_all(&payload)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, path)?;
    guard.disarm();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        sync_dir(parent)?;
    }
    Ok(())
}
