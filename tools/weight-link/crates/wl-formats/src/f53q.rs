use std::fmt::Write as FmtWrite;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde::Serialize;
use wl_core::{LayerSpec, QuantType, TierKind, is_valid_worker_name};

use crate::FormatError;
use crate::binary::{TempFileGuard, pread_exact, sync_dir};
use crate::k3lnk::{K3LnkHeader, K3LnkWorker, LinkedResident};

const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Paths emitted for one `RemoteWorker` targeting `f53q serve`.
#[derive(Debug, Clone, Serialize)]
pub struct WorkerBundlePaths {
    pub worker_name: String,
    pub endpoint: String,
    pub set_path: String,
    pub idx_path: String,
    pub bin_path: Option<String>,
    pub record_count: u32,
    pub slab_bytes: u64,
}

fn supports_f53q_record(spec: &LayerSpec) -> bool {
    let Some(gt) = spec.gate_type() else {
        return false;
    };
    if gt != spec.up_type() {
        return false;
    }
    matches!(
        (gt, spec.down_type()),
        (QuantType::Q4K, QuantType::Q5K)
            | (QuantType::Q5K, QuantType::Q6K)
            | (QuantType::Q4K, QuantType::Q6K)
            | (QuantType::Iq3Kt, QuantType::Iq3Kt)
            | (QuantType::Iq3Kt, QuantType::Iq4Kt)
            | (QuantType::Iq4Kt, QuantType::Iq4Kt)
            | (QuantType::Iq4Kt, QuantType::Iq3Kt)
    )
}

/// Writes `<out_dir>/<worker>.set`, `<worker>.idx`, and optionally `<worker>.bin`
/// from verified `RemoteWorker` canonical slabs inside `.k3lnk`.
pub fn emit_f53q_bundles(
    lnk_file: &File,
    header: &K3LnkHeader,
    layers: &[LayerSpec],
    workers: &[K3LnkWorker],
    residents: &[LinkedResident],
    out_dir: &Path,
    emit_bins: bool,
) -> Result<Vec<WorkerBundlePaths>, FormatError> {
    fs::create_dir_all(out_dir)?;
    let mut results = Vec::with_capacity(workers.len());
    let mut per_worker: Vec<Vec<&LinkedResident>> = vec![Vec::new(); workers.len()];

    for entry in residents {
        if entry.tier == TierKind::RemoteWorker {
            let wi = usize::from(entry.worker_index);
            let bucket = per_worker.get_mut(wi).ok_or_else(|| {
                FormatError::InvalidFormat(format!("worker index {wi} out of range"))
            })?;
            bucket.push(entry);
        }
    }

    let mut copy_buf = if emit_bins {
        vec![0u8; STREAM_CHUNK_BYTES]
    } else {
        Vec::new()
    };

    for (wi, worker) in workers.iter().enumerate() {
        if !is_valid_worker_name(&worker.name) {
            return Err(FormatError::InvalidFormat(format!(
                "unsafe worker name '{}'",
                worker.name
            )));
        }

        let mut entries = std::mem::take(&mut per_worker[wi]);
        entries.sort_by_key(|e| (e.layer_ord, e.expert));

        let mut set_text = String::with_capacity(entries.len() * 12);
        let mut idx_text = String::with_capacity(entries.len() * 32);

        for entry in &entries {
            let spec = layers.get(usize::from(entry.layer_ord)).ok_or_else(|| {
                FormatError::InvalidFormat("resident entry layer_ord out of bounds".into())
            })?;
            if !supports_f53q_record(spec) {
                return Err(FormatError::InvalidFormat(format!(
                    "f53q does not support layer {} ({:?}/{}/{})",
                    spec.layer_id(),
                    spec.gate_type().map(QuantType::name),
                    spec.up_type().name(),
                    spec.down_type().name()
                )));
            }
            let gid =
                u64::from(spec.layer_id()) * u64::from(header.n_expert) + u64::from(entry.expert);
            let rel_off = entry
                .file_offset
                .checked_sub(worker.slab_offset_in_file)
                .ok_or_else(|| {
                    FormatError::InvalidFormat("remote record precedes worker slab".into())
                })?;
            let gate_ty = spec.gate_type().map_or(0, QuantType::as_u32);
            let down_ty = spec.down_type().as_u32();

            let _ = writeln!(&mut set_text, "{} {}", spec.layer_id(), entry.expert);
            let _ = writeln!(&mut idx_text, "{gid} {rel_off} {gate_ty} {down_ty}");
        }

        let set_path = out_dir.join(format!("{}.set", worker.name));
        let idx_path = out_dir.join(format!("{}.idx", worker.name));
        write_atomic_bytes(&set_path, set_text.as_bytes())?;
        write_atomic_bytes(&idx_path, idx_text.as_bytes())?;

        let bin_path = if emit_bins {
            let bp = out_dir.join(format!("{}.bin", worker.name));
            stream_slab_atomic(
                lnk_file,
                worker.slab_offset_in_file,
                worker.slab_bytes,
                &bp,
                &mut copy_buf,
            )?;
            Some(bp.display().to_string())
        } else {
            None
        };

        results.push(WorkerBundlePaths {
            worker_name: worker.name.clone(),
            endpoint: worker.endpoint.clone(),
            set_path: set_path.display().to_string(),
            idx_path: idx_path.display().to_string(),
            bin_path,
            record_count: worker.record_count,
            slab_bytes: worker.slab_bytes,
        });
    }

    sync_dir(out_dir)?;
    Ok(results)
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), FormatError> {
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("bundle");
    let tmp = path.with_file_name(format!("{name}.tmp.{pid}"));
    let mut guard = TempFileGuard::new(tmp.clone());
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, path)?;
    guard.disarm();
    Ok(())
}

fn stream_slab_atomic(
    lnk_file: &File,
    slab_offset: u64,
    slab_bytes: u64,
    out_path: &Path,
    buf: &mut [u8],
) -> Result<(), FormatError> {
    let pid = std::process::id();
    let name = out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("worker.bin");
    let tmp = out_path.with_file_name(format!("{name}.tmp.{pid}"));
    let mut guard = TempFileGuard::new(tmp.clone());
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp)?;

    let mut pos = 0u64;
    while pos < slab_bytes {
        let take = ((slab_bytes - pos).min(buf.len() as u64)) as usize;
        pread_exact(lnk_file, &mut buf[..take], slab_offset + pos)?;
        out.write_all(&buf[..take])?;
        pos += take as u64;
    }
    out.sync_all()?;
    drop(out);
    fs::rename(&tmp, out_path)?;
    guard.disarm();
    Ok(())
}
