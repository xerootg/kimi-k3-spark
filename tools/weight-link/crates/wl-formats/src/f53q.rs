use std::fmt::Write as FmtWrite;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

use serde::Serialize;
use wl_core::{LayerSpec, LayoutTag, QuantType, TierKind, is_valid_worker_name};

use crate::FormatError;
use crate::binary::{TempFileGuard, pread_exact, sync_dir};
use crate::k3lnk::{K3LnkHeader, K3LnkWorker, LinkedResident};

const STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Controls mirroring of excess worker RAM and optional host-bank tail spilling into worker bundles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorkerMirrorConfig {
    pub mirror_workers: bool,
    pub host_spill_bytes: u64,
}

/// Paths emitted for one `RemoteWorker` targeting `f53q serve`.
#[derive(Debug, Clone, Serialize)]
pub struct WorkerBundlePaths {
    pub worker_name: String,
    pub endpoint: String,
    pub set_path: String,
    pub idx_path: String,
    pub bin_path: Option<String>,
    pub record_count: u32,
    pub primary_records: u32,
    pub mirrored_records: u32,
    pub host_spill_records: u32,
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
            | (QuantType::Iq2Xs, QuantType::Iq3Xxs)
            | (QuantType::Iq2Xs, QuantType::Iq4Xs)
            | (QuantType::Iq3Xxs, QuantType::Iq4Xs)
    )
}

fn validate_entry_for_f53q<'a>(
    entry: &LinkedResident,
    layers: &'a [LayerSpec],
) -> Result<&'a LayerSpec, FormatError> {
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
    Ok(spec)
}

fn cmp_entries_hot_first(
    a: &LinkedResident,
    b: &LinkedResident,
    layers: &[LayerSpec],
    n_expert: u32,
) -> std::cmp::Ordering {
    let lid_a = layers[usize::from(a.layer_ord)].layer_id();
    let lid_b = layers[usize::from(b.layer_ord)].layer_id();
    let ta = u32::from(a.expert).wrapping_add(lid_a.wrapping_mul(37)) % n_expert;
    let tb = u32::from(b.expert).wrapping_add(lid_b.wrapping_mul(37)) % n_expert;
    b.trace_count
        .cmp(&a.trace_count)
        .then_with(|| ta.cmp(&tb))
        .then_with(|| lid_a.cmp(&lid_b))
        .then_with(|| a.expert.cmp(&b.expert))
}

/// Writes `<out_dir>/<worker>.set`, `<worker>.idx`, and optionally `<worker>.bin`
/// from verified slabs inside `.k3lnk`, optionally spilling cold `HostBank` records
/// and mirroring sibling records into spare worker RAM.
#[allow(clippy::too_many_arguments)]
pub fn emit_f53q_bundles(
    lnk_file: &File,
    header: &K3LnkHeader,
    layers: &[LayerSpec],
    workers: &[K3LnkWorker],
    residents: &[LinkedResident],
    out_dir: &Path,
    emit_bins: bool,
    mirror: WorkerMirrorConfig,
) -> Result<Vec<WorkerBundlePaths>, FormatError> {
    if header.n_expert == 0 {
        return Err(FormatError::InvalidFormat(
            "header n_expert must be non-zero".into(),
        ));
    }
    fs::create_dir_all(out_dir)?;
    let nw = workers.len();
    let n_res = residents.len();

    let mut per_worker_indices: Vec<Vec<usize>> = vec![Vec::new(); nw];
    let mut has_rec: Vec<Vec<bool>> = vec![vec![false; n_res]; nw];
    let mut used_bytes: Vec<u64> = vec![0u64; nw];
    let mut primary_counts: Vec<u32> = vec![0u32; nw];
    let mut mirrored_counts: Vec<u32> = vec![0u32; nw];
    let mut spill_counts: Vec<u32> = vec![0u32; nw];

    for (idx, entry) in residents.iter().enumerate() {
        if entry.tier == TierKind::RemoteWorker {
            let wi = usize::from(entry.worker_index);
            if wi >= nw {
                return Err(FormatError::InvalidFormat(format!(
                    "worker index {wi} out of range"
                )));
            }
            validate_entry_for_f53q(entry, layers)?;
            per_worker_indices[wi].push(idx);
            has_rec[wi][idx] = true;
            used_bytes[wi] = used_bytes[wi]
                .checked_add(entry.record_len)
                .ok_or_else(|| FormatError::InvalidFormat("worker slab bytes overflow".into()))?;
            primary_counts[wi] = primary_counts[wi]
                .checked_add(1)
                .ok_or_else(|| FormatError::InvalidFormat("worker record count overflow".into()))?;
        }
    }

    let mut spilled_indices = Vec::new();
    let rebundle = mirror.mirror_workers || mirror.host_spill_bytes > 0;
    if rebundle && !emit_bins {
        return Err(FormatError::InvalidFormat(
            "worker mirroring or host spill requires emit_worker_bins".into(),
        ));
    }

    if mirror.host_spill_bytes > 0 && nw > 0 {
        let mut host_cands: Vec<usize> = residents
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| {
                (e.tier == TierKind::HostBank
                    && e.layout == LayoutTag::Canonical
                    && validate_entry_for_f53q(e, layers).is_ok())
                .then_some(idx)
            })
            .collect();
        // Coldest HostBank entries spill first (reverse of hot-first order).
        host_cands.sort_by(|&ia, &ib| {
            cmp_entries_hot_first(&residents[ib], &residents[ia], layers, header.n_expert)
        });

        let weights: Vec<f64> = workers
            .iter()
            .map(|w| 100.0 / (w.us_per_pair_x100.max(1) as f64))
            .collect();
        let mut credits = vec![0.0_f64; nw];
        let mut spill_assigned = 0u64;

        for idx in host_cands {
            let rlen = residents[idx].record_len;
            if spill_assigned.saturating_add(rlen) > mirror.host_spill_bytes {
                continue;
            }
            let mut active_w = 0.0_f64;
            for wi in 0..nw {
                if !has_rec[wi][idx]
                    && used_bytes[wi]
                        .checked_add(rlen)
                        .is_some_and(|u| u <= workers[wi].ram_bytes)
                {
                    active_w += weights[wi];
                }
            }
            if active_w <= 0.0 {
                continue;
            }
            let mut best_wi = None;
            let mut best_credit = f64::NEG_INFINITY;
            for wi in 0..nw {
                if !has_rec[wi][idx]
                    && used_bytes[wi]
                        .checked_add(rlen)
                        .is_some_and(|u| u <= workers[wi].ram_bytes)
                {
                    credits[wi] += weights[wi];
                    if credits[wi] > best_credit {
                        best_credit = credits[wi];
                        best_wi = Some(wi);
                    }
                }
            }
            let Some(chosen) = best_wi else {
                continue;
            };
            credits[chosen] -= active_w;
            has_rec[chosen][idx] = true;
            per_worker_indices[chosen].push(idx);
            used_bytes[chosen] += rlen;
            spill_counts[chosen] = spill_counts[chosen]
                .checked_add(1)
                .ok_or_else(|| FormatError::InvalidFormat("spill count overflow".into()))?;
            spilled_indices.push(idx);
            spill_assigned += rlen;
        }
    }

    if mirror.mirror_workers && nw > 0 {
        let mut remote_hot: Vec<usize> = residents
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| {
                (e.tier == TierKind::RemoteWorker && e.layout == LayoutTag::Canonical)
                    .then_some(idx)
            })
            .collect();
        remote_hot.sort_by(|&ia, &ib| {
            cmp_entries_hot_first(&residents[ia], &residents[ib], layers, header.n_expert)
        });

        let mut spill_hot = spilled_indices.clone();
        spill_hot.sort_by(|&ia, &ib| {
            cmp_entries_hot_first(&residents[ia], &residents[ib], layers, header.n_expert)
        });

        let mut mirror_cands = Vec::with_capacity(remote_hot.len() + spill_hot.len());
        mirror_cands.extend(remote_hot);
        mirror_cands.extend(spill_hot);

        for wi in 0..nw {
            for &idx in &mirror_cands {
                if has_rec[wi][idx] {
                    continue;
                }
                let rlen = residents[idx].record_len;
                let Some(next_used) = used_bytes[wi].checked_add(rlen) else {
                    continue;
                };
                if next_used > workers[wi].ram_bytes {
                    continue;
                }
                has_rec[wi][idx] = true;
                per_worker_indices[wi].push(idx);
                used_bytes[wi] = next_used;
                mirrored_counts[wi] = mirrored_counts[wi]
                    .checked_add(1)
                    .ok_or_else(|| FormatError::InvalidFormat("mirrored count overflow".into()))?;
            }
        }
    }

    let mut copy_buf = if emit_bins {
        vec![0u8; STREAM_CHUNK_BYTES]
    } else {
        Vec::new()
    };

    let mut results = Vec::with_capacity(nw);
    for (wi, worker) in workers.iter().enumerate() {
        if !is_valid_worker_name(&worker.name) {
            return Err(FormatError::InvalidFormat(format!(
                "unsafe worker name '{}'",
                worker.name
            )));
        }

        let mut indices = std::mem::take(&mut per_worker_indices[wi]);
        indices.sort_by_key(|&idx| (residents[idx].layer_ord, residents[idx].expert));

        let mut set_text = String::with_capacity(indices.len() * 12);
        let mut idx_text = String::with_capacity(indices.len() * 32);
        let mut seq_off = 0u64;

        for &idx in &indices {
            let entry = &residents[idx];
            let spec = validate_entry_for_f53q(entry, layers)?;
            let gid =
                u64::from(spec.layer_id()) * u64::from(header.n_expert) + u64::from(entry.expert);
            let rel_off = if !rebundle {
                entry
                    .file_offset
                    .checked_sub(worker.slab_offset_in_file)
                    .ok_or_else(|| {
                        FormatError::InvalidFormat("remote record precedes worker slab".into())
                    })?
            } else {
                let off = seq_off;
                seq_off = seq_off.checked_add(entry.record_len).ok_or_else(|| {
                    FormatError::InvalidFormat("worker bundle offset overflow".into())
                })?;
                off
            };
            let gate_ty = spec.gate_type().map_or(0, QuantType::as_u32);
            let down_ty = spec.down_type().as_u32();

            let _ = writeln!(&mut set_text, "{} {}", spec.layer_id(), entry.expert);
            let _ = writeln!(&mut idx_text, "{gid} {rel_off} {gate_ty} {down_ty}");
        }

        let bp = out_dir.join(format!("{}.bin", worker.name));
        let bin_path = if emit_bins {
            if !rebundle {
                stream_slab_atomic(
                    lnk_file,
                    worker.slab_offset_in_file,
                    worker.slab_bytes,
                    &bp,
                    &mut copy_buf,
                )?;
            } else {
                let ordered_entries: Vec<LinkedResident> =
                    indices.iter().map(|&idx| residents[idx]).collect();
                stream_records_atomic(lnk_file, &ordered_entries, &bp, &mut copy_buf)?;
            }
            Some(bp.display().to_string())
        } else {
            if let Err(err) = fs::remove_file(&bp)
                && err.kind() != std::io::ErrorKind::NotFound
            {
                return Err(err.into());
            }
            None
        };

        let set_path = out_dir.join(format!("{}.set", worker.name));
        let idx_path = out_dir.join(format!("{}.idx", worker.name));
        write_atomic_bytes(&idx_path, idx_text.as_bytes())?;
        write_atomic_bytes(&set_path, set_text.as_bytes())?;

        let record_count = u32::try_from(indices.len()).map_err(|_| {
            FormatError::InvalidFormat("worker bundle record_count overflow".into())
        })?;
        let slab_bytes = if !rebundle {
            worker.slab_bytes
        } else {
            used_bytes[wi]
        };

        results.push(WorkerBundlePaths {
            worker_name: worker.name.clone(),
            endpoint: worker.endpoint.clone(),
            set_path: set_path.display().to_string(),
            idx_path: idx_path.display().to_string(),
            bin_path,
            record_count,
            primary_records: primary_counts[wi],
            mirrored_records: mirrored_counts[wi],
            host_spill_records: spill_counts[wi],
            slab_bytes,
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
    stream_ranges_atomic(lnk_file, &[(slab_offset, slab_bytes)], out_path, buf)
}

fn stream_records_atomic(
    lnk_file: &File,
    entries: &[LinkedResident],
    out_path: &Path,
    buf: &mut [u8],
) -> Result<(), FormatError> {
    let ranges: Vec<(u64, u64)> = entries
        .iter()
        .map(|e| (e.file_offset, e.record_len))
        .collect();
    stream_ranges_atomic(lnk_file, &ranges, out_path, buf)
}

fn stream_ranges_atomic(
    lnk_file: &File,
    ranges: &[(u64, u64)],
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

    for &(base_off, len) in ranges {
        let mut pos = 0u64;
        while pos < len {
            let take = ((len - pos).min(buf.len() as u64)) as usize;
            pread_exact(lnk_file, &mut buf[..take], base_off + pos)?;
            out.write_all(&buf[..take])?;
            pos += take as u64;
        }
    }
    out.sync_all()?;
    drop(out);
    fs::rename(&tmp, out_path)?;
    guard.disarm();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::supports_f53q_record;
    use wl_core::{CoreError, LayerSpec, QuantType};

    fn supported(gt: QuantType, dt: QuantType) -> Result<bool, CoreError> {
        Ok(supports_f53q_record(&LayerSpec::new(
            5,
            Some(gt),
            gt,
            dt,
            4096,
            2048,
        )?))
    }

    #[test]
    fn f53q_records_cover_the_ud_q2_k_xl_type_pairs() -> Result<(), CoreError> {
        assert!(supported(QuantType::Iq2Xs, QuantType::Iq3Xxs)?);
        assert!(supported(QuantType::Iq2Xs, QuantType::Iq4Xs)?);
        assert!(supported(QuantType::Iq3Xxs, QuantType::Iq4Xs)?);
        assert!(supported(QuantType::Q4K, QuantType::Q5K)?);
        assert!(!supported(QuantType::Q2K, QuantType::Q3K)?);
        assert!(!supported(QuantType::Iq4Xs, QuantType::Iq3Xxs)?);
        Ok(())
    }
}
