use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use wl_core::{
    BucketedRates, ExpertDigest, HardwareRates, KernelLayout, LayerSpec, LayoutTag, MatrixRole,
    PlacementConfig, TierBudgets, TierKind, WorkerSpec, anchor_row, checked_align_up,
    estimate_bytes_per_token, is_valid_worker_name, plan_placement, spot_check_indices,
};
use wl_trellis::{
    hash_expert_record_in_layout, hash_row_in_layout, target_row_bytes,
    transform_matrix_from_canonical,
};

use crate::FormatError;
use crate::binary::{
    DIGEST_ENTRY_SIZE, LAYER_ENTRY_SIZE, TempFileGuard, checked_usize, decode_digest_entry,
    decode_layer_entry, encode_digest_entry, encode_layer_entry, hex_bytes, pread_exact,
    pwrite_all, read_fixed_ascii, read_u16_le, read_u32_le, read_u64_le, sync_dir,
    write_fixed_ascii,
};
use crate::f53q::{WorkerBundlePaths, WorkerMirrorConfig, emit_f53q_bundles};
use crate::k3obj::{K3ObjFile, LayerInspectEntry};
use crate::trace::parse_routing_trace;

pub const K3LNK_MAGIC: &[u8; 8] = b"K3LNK\x00\x01\x00";
pub const K3LNK_HEADER_SIZE: usize = 192;
pub const K3LNK_WORKER_ENTRY_SIZE: usize = 128;
pub const K3LNK_RESIDENT_ENTRY_SIZE: usize = 32;
pub const DEFAULT_SPOT_SAMPLES: usize = 64;

const FLAG_ALLOW_WIDEN: u8 = 1 << 0;
const FLAG_NVME_DIRECT_IO: u8 = 1 << 1;
const FLAG_HAS_TRACE: u8 = 1 << 2;

/// Parsed `.k3lnk` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct K3LnkHeader {
    pub link_key: [u8; 32],
    pub manifest_hash: [u8; 32],
    pub arch_id: String,
    pub n_layers: u32,
    pub n_expert: u32,
    pub n_workers: u32,
    pub kernel_layout: KernelLayout,
    pub allow_widen: bool,
    pub nvme_direct_io: bool,
    pub has_trace: bool,
    pub spine_bytes: u64,
    pub device_arena_off: u64,
    pub host_arena_off: u64,
    pub remote_arena_off: u64,
    pub nvme_arena_off: u64,
    pub total_file_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct K3LnkWorker {
    pub name: String,
    pub endpoint: String,
    pub ram_bytes: u64,
    pub us_per_pair_x100: u64,
    pub record_count: u32,
    pub slab_offset_in_file: u64,
    pub slab_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinkedResident {
    pub layer_ord: u16,
    pub expert: u16,
    pub tier: TierKind,
    pub layout: LayoutTag,
    pub worker_index: u16,
    pub file_offset: u64,
    pub record_len: u64,
    pub trace_count: u64,
}

#[derive(Debug)]
pub struct K3LnkFile {
    file: File,
    header: K3LnkHeader,
    layers: Vec<LayerSpec>,
    workers: Vec<K3LnkWorker>,
    residents: Vec<LinkedResident>,
    digests: Vec<ExpertDigest>,
}

/// Options driving Pass B `.k3obj -> .k3lnk` linking.
#[derive(Debug)]
pub struct LinkRequest<'a> {
    pub cache_dir: &'a Path,
    pub kernel_layout: KernelLayout,
    pub budgets: TierBudgets,
    pub workers: &'a [WorkerSpec],
    pub rates: &'a HardwareRates,
    pub trace_path: Option<&'a Path>,
    pub allow_widen: bool,
    pub nvme_direct_io: bool,
    pub emit_f53q: bool,
    pub emit_worker_bins: bool,
    pub mirror: WorkerMirrorConfig,
    pub symlink: Option<&'a Path>,
    pub force: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub path: String,
    pub link_key: String,
    pub full_sweep: bool,
    pub experts_checked: usize,
    pub elapsed_us: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LinkSummary {
    pub cache_hit: bool,
    pub k3lnk_path: String,
    pub link_key: String,
    pub manifest_hash: String,
    pub kernel_layout: String,
    pub total_file_bytes: u64,
    pub device_records: usize,
    pub device_bytes: u64,
    pub host_records: usize,
    pub host_bytes: u64,
    pub device_widened_records: usize,
    pub host_widened_records: usize,
    pub remote_records: usize,
    pub remote_bytes: u64,
    pub nvme_records: usize,
    pub nvme_bytes: u64,
    pub verify_experts_checked: usize,
    pub verify_elapsed_us: u64,
    pub worker_bundles: Vec<WorkerBundlePaths>,
}

#[derive(Debug, Clone, Serialize)]
pub enum LinkOutcome {
    CacheHit(LinkSummary),
    Linked(LinkSummary),
}

impl LinkOutcome {
    pub fn summary(&self) -> &LinkSummary {
        match self {
            Self::CacheHit(s) | Self::Linked(s) => s,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct K3LnkInspector {
    pub kind: &'static str,
    pub path: String,
    pub arch_id: String,
    pub link_key: String,
    pub manifest_hash: String,
    pub kernel_layout: String,
    pub allow_widen: bool,
    pub nvme_direct_io: bool,
    pub has_trace: bool,
    pub n_layers: u32,
    pub n_expert: u32,
    pub spine_bytes: u64,
    pub bytes_per_token_top8: u64,
    pub total_file_bytes: u64,
    pub tier_counts: TierCountInspect,
    pub workers: Vec<WorkerInspectEntry>,
    pub layers: Vec<LayerInspectEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TierCountInspect {
    pub device_bank: usize,
    pub host_bank: usize,
    pub remote_worker: usize,
    pub local_nvme: usize,
    pub widened_records: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerInspectEntry {
    pub name: String,
    pub endpoint: String,
    pub ram_bytes: u64,
    pub us_per_pair_x100: u64,
    pub record_count: u32,
    pub slab_offset_in_file: u64,
    pub slab_bytes: u64,
}

/// Computes the deterministic `blake3` `link_key` from Pass A manifest, trace digest,
/// 5 % probe buckets, tier budgets, worker descriptors, kernel ABI layout, widen flag,
/// and NVMe direct-I/O flag.
#[allow(clippy::too_many_arguments)]
pub fn compute_link_key(
    manifest_hash: &[u8; 32],
    trace_hash: &[u8; 32],
    bucketed_rates: &BucketedRates,
    budgets: TierBudgets,
    workers: &[WorkerSpec],
    kernel_layout: KernelLayout,
    allow_widen: bool,
    nvme_direct_io: bool,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"K3LNK-v1");
    h.update(manifest_hash);
    h.update(trace_hash);
    for band in [
        bucketed_rates.device_bus_band,
        bucketed_rates.host_seq_band,
        bucketed_rates.host_gather_band,
        bucketed_rates.nvme_rand_band,
        bucketed_rates.iq3_single_band,
        bucketed_rates.iq3_all_band,
        bucketed_rates.iq4_single_band,
        bucketed_rates.iq4_all_band,
    ] {
        h.update(&band.to_le_bytes());
    }
    h.update(&budgets.device_bytes.to_le_bytes());
    h.update(&budgets.host_bytes.to_le_bytes());
    h.update(&(workers.len() as u32).to_le_bytes());
    for w in workers {
        h.update(&(w.name().len() as u32).to_le_bytes());
        h.update(w.name().as_bytes());
        h.update(&(w.endpoint().len() as u32).to_le_bytes());
        h.update(w.endpoint().as_bytes());
        h.update(&w.ram_bytes().to_le_bytes());
        h.update(&w.us_per_pair_x100().to_le_bytes());
    }
    h.update(&[
        kernel_layout as u8,
        u8::from(allow_widen),
        u8::from(nvme_direct_io),
    ]);
    *h.finalize().as_bytes()
}

pub fn hex_32(bytes: &[u8; 32]) -> String {
    hex_bytes(bytes)
}

fn compute_trace_hash(has_trace: bool, trace_counts: &[u64]) -> [u8; 32] {
    if !has_trace || trace_counts.iter().all(|&c| c == 0) {
        return [0u8; 32];
    }
    let mut h = blake3::Hasher::new();
    h.update(b"K3TRACE-v1");
    for &c in trace_counts {
        h.update(&c.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

impl K3LnkFile {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < K3LNK_HEADER_SIZE as u64 {
            return Err(FormatError::InvalidFormat("short .k3lnk header".into()));
        }
        let mut hdr = [0u8; K3LNK_HEADER_SIZE];
        pread_exact(&file, &mut hdr, 0)?;
        if &hdr[0..8] != K3LNK_MAGIC {
            return Err(FormatError::InvalidFormat("bad .k3lnk magic".into()));
        }

        let mut link_key = [0u8; 32];
        link_key.copy_from_slice(&hdr[8..40]);
        let mut manifest_hash = [0u8; 32];
        manifest_hash.copy_from_slice(&hdr[40..72]);
        let arch_id = read_fixed_ascii(&hdr[72..104]);
        let n_layers = read_u32_le(&hdr[104..108])?;
        let n_expert = read_u32_le(&hdr[108..112])?;
        let n_workers = read_u32_le(&hdr[112..116])?;
        let kernel_layout = KernelLayout::from_u8(hdr[116]).ok_or_else(|| {
            FormatError::InvalidFormat(format!("invalid kernel_layout byte {}", hdr[116]))
        })?;
        let flags = hdr[117];
        let allow_widen = (flags & FLAG_ALLOW_WIDEN) != 0;
        let nvme_direct_io = (flags & FLAG_NVME_DIRECT_IO) != 0;
        let has_trace = (flags & FLAG_HAS_TRACE) != 0;
        let spine_bytes = read_u64_le(&hdr[120..128])?;
        let device_arena_off = read_u64_le(&hdr[128..136])?;
        let host_arena_off = read_u64_le(&hdr[136..144])?;
        let remote_arena_off = read_u64_le(&hdr[144..152])?;
        let nvme_arena_off = read_u64_le(&hdr[152..160])?;
        let total_file_bytes = read_u64_le(&hdr[160..168])?;

        if n_layers == 0 || n_expert == 0 {
            return Err(FormatError::InvalidFormat(
                ".k3lnk declares zero layers or experts".into(),
            ));
        }
        if total_file_bytes != file_len {
            return Err(FormatError::InvalidFormat(format!(
                ".k3lnk file size mismatch: header declares {total_file_bytes}, actual {file_len}"
            )));
        }

        let total_records = (n_layers as usize)
            .checked_mul(n_expert as usize)
            .ok_or_else(|| FormatError::InvalidFormat(".k3lnk record count overflow".into()))?;
        let layers_off = K3LNK_HEADER_SIZE as u64;
        let layers_bytes = (n_layers as usize)
            .checked_mul(LAYER_ENTRY_SIZE)
            .ok_or_else(|| FormatError::InvalidFormat(".k3lnk layer table overflow".into()))?;
        let workers_off = layers_off.checked_add(layers_bytes as u64).ok_or_else(|| {
            FormatError::InvalidFormat(".k3lnk worker table offset overflow".into())
        })?;
        let workers_bytes = (n_workers as usize)
            .checked_mul(K3LNK_WORKER_ENTRY_SIZE)
            .ok_or_else(|| FormatError::InvalidFormat(".k3lnk worker table overflow".into()))?;
        let residents_off = workers_off
            .checked_add(workers_bytes as u64)
            .ok_or_else(|| {
                FormatError::InvalidFormat(".k3lnk resident table offset overflow".into())
            })?;
        let residents_bytes = total_records
            .checked_mul(K3LNK_RESIDENT_ENTRY_SIZE)
            .ok_or_else(|| FormatError::InvalidFormat(".k3lnk resident table overflow".into()))?;
        let digests_off = residents_off
            .checked_add(residents_bytes as u64)
            .ok_or_else(|| {
                FormatError::InvalidFormat(".k3lnk digest table offset overflow".into())
            })?;
        let digests_bytes = total_records
            .checked_mul(DIGEST_ENTRY_SIZE)
            .ok_or_else(|| FormatError::InvalidFormat(".k3lnk digest table overflow".into()))?;
        let meta_end = digests_off
            .checked_add(digests_bytes as u64)
            .ok_or_else(|| FormatError::InvalidFormat(".k3lnk metadata size overflow".into()))?;

        if meta_end > total_file_bytes || device_arena_off < meta_end {
            return Err(FormatError::InvalidFormat(
                ".k3lnk metadata tables exceed file or overlap arenas".into(),
            ));
        }

        let mut layers_buf = vec![0u8; layers_bytes];
        pread_exact(&file, &mut layers_buf, layers_off)?;
        let mut layers = Vec::with_capacity(n_layers as usize);
        let mut seen_layers = BTreeSet::new();
        for chunk in layers_buf.as_chunks::<LAYER_ENTRY_SIZE>().0 {
            let (spec, _) = decode_layer_entry(chunk)?;
            if !seen_layers.insert(spec.layer_id()) {
                return Err(FormatError::InvalidFormat(format!(
                    "duplicate layer {} in .k3lnk",
                    spec.layer_id()
                )));
            }
            layers.push(spec);
        }

        let mut workers_buf = vec![0u8; workers_bytes];
        pread_exact(&file, &mut workers_buf, workers_off)?;
        let mut workers = Vec::with_capacity(n_workers as usize);
        let mut seen_workers = BTreeSet::new();
        for chunk in workers_buf.as_chunks::<K3LNK_WORKER_ENTRY_SIZE>().0 {
            let name = read_fixed_ascii(&chunk[0..32]);
            if !is_valid_worker_name(&name) || !seen_workers.insert(name.clone()) {
                return Err(FormatError::InvalidFormat(format!(
                    "invalid or duplicate worker name '{name}' in .k3lnk"
                )));
            }
            let endpoint = read_fixed_ascii(&chunk[32..96]);
            let ram_bytes = read_u64_le(&chunk[96..104])?;
            let us_per_pair_x100 = read_u64_le(&chunk[104..112])?;
            let record_count = read_u32_le(&chunk[112..116])?;
            let slab_offset_in_file = read_u64_le(&chunk[120..128])?;
            if slab_offset_in_file > total_file_bytes {
                return Err(FormatError::InvalidFormat(format!(
                    "worker '{name}' slab offset out of bounds"
                )));
            }
            workers.push(K3LnkWorker {
                name,
                endpoint,
                ram_bytes,
                us_per_pair_x100,
                record_count,
                slab_offset_in_file,
                slab_bytes: 0,
            });
        }

        let mut residents_buf = vec![0u8; residents_bytes];
        pread_exact(&file, &mut residents_buf, residents_off)?;
        let mut residents = Vec::with_capacity(total_records);
        let nx_usize = n_expert as usize;
        for (flat, chunk) in residents_buf
            .as_chunks::<K3LNK_RESIDENT_ENTRY_SIZE>()
            .0
            .iter()
            .enumerate()
        {
            let layer_ord = read_u16_le(&chunk[0..2])?;
            let expert = read_u16_le(&chunk[2..4])?;
            let expected_lo = flat / nx_usize;
            let expected_exp = flat % nx_usize;
            if usize::from(layer_ord) != expected_lo || usize::from(expert) != expected_exp {
                return Err(FormatError::InvalidFormat(format!(
                    "resident slot {flat} declares ({layer_ord}, {expert}) instead of ({expected_lo}, {expected_exp})"
                )));
            }

            let tier = TierKind::from_u8(chunk[4]).ok_or_else(|| {
                FormatError::InvalidFormat(format!("invalid tier byte {}", chunk[4]))
            })?;
            let layout = LayoutTag::from_u8(chunk[5]).ok_or_else(|| {
                FormatError::InvalidFormat(format!("invalid layout byte {}", chunk[5]))
            })?;
            let worker_index = read_u16_le(&chunk[6..8])?;
            let file_offset = read_u64_le(&chunk[8..16])?;
            let record_len = read_u64_le(&chunk[16..24])?;
            let trace_count = read_u64_le(&chunk[24..32])?;

            let spec = &layers[usize::from(layer_ord)];
            let expected_len = spec.record_bytes_for_layout(layout);
            if record_len != expected_len {
                return Err(FormatError::InvalidFormat(format!(
                    "resident record length {record_len} != expected {expected_len}"
                )));
            }
            let rec_end = file_offset
                .checked_add(record_len)
                .ok_or_else(|| FormatError::InvalidFormat("resident record end overflow".into()))?;
            if file_offset < device_arena_off || rec_end > total_file_bytes {
                return Err(FormatError::InvalidFormat(
                    "resident record span out of .k3lnk bounds".into(),
                ));
            }
            if tier == TierKind::RemoteWorker {
                let wi = usize::from(worker_index);
                let Some(w) = workers.get_mut(wi) else {
                    return Err(FormatError::InvalidFormat(format!(
                        "resident remote entry references missing worker {wi}"
                    )));
                };
                w.slab_bytes = w.slab_bytes.checked_add(record_len).ok_or_else(|| {
                    FormatError::InvalidFormat("worker slab byte total overflow".into())
                })?;
            }

            residents.push(LinkedResident {
                layer_ord,
                expert,
                tier,
                layout,
                worker_index,
                file_offset,
                record_len,
                trace_count,
            });
        }

        for w in &workers {
            let slab_end = w
                .slab_offset_in_file
                .checked_add(w.slab_bytes)
                .ok_or_else(|| {
                    FormatError::InvalidFormat(format!("worker '{}' slab end overflow", w.name))
                })?;
            if slab_end > total_file_bytes {
                return Err(FormatError::InvalidFormat(format!(
                    "worker '{}' slab extends past EOF ({slab_end} > {total_file_bytes})",
                    w.name
                )));
            }
        }
        for entry in residents
            .iter()
            .filter(|r| r.tier == TierKind::RemoteWorker)
        {
            let w = &workers[usize::from(entry.worker_index)];
            let slab_end = w.slab_offset_in_file + w.slab_bytes;
            let rec_end = entry.file_offset + entry.record_len;
            if entry.file_offset < w.slab_offset_in_file || rec_end > slab_end {
                return Err(FormatError::InvalidFormat(format!(
                    "remote resident entry falls outside worker '{}' slab",
                    w.name
                )));
            }
        }

        let mut digests_buf = vec![0u8; digests_bytes];
        pread_exact(&file, &mut digests_buf, digests_off)?;
        let mut digests = Vec::with_capacity(total_records);
        for chunk in digests_buf.as_chunks::<DIGEST_ENTRY_SIZE>().0 {
            digests.push(decode_digest_entry(chunk)?);
        }

        let header = K3LnkHeader {
            link_key,
            manifest_hash,
            arch_id,
            n_layers,
            n_expert,
            n_workers,
            kernel_layout,
            allow_widen,
            nvme_direct_io,
            has_trace,
            spine_bytes,
            device_arena_off,
            host_arena_off,
            remote_arena_off,
            nvme_arena_off,
            total_file_bytes,
        };

        Ok(Self {
            file,
            header,
            layers,
            workers,
            residents,
            digests,
        })
    }

    pub const fn header(&self) -> &K3LnkHeader {
        &self.header
    }

    pub fn layers(&self) -> &[LayerSpec] {
        &self.layers
    }

    pub fn workers(&self) -> &[K3LnkWorker] {
        &self.workers
    }

    pub fn residents(&self) -> &[LinkedResident] {
        &self.residents
    }

    pub fn digests(&self) -> &[ExpertDigest] {
        &self.digests
    }

    /// Reads one resident record directly by `(layer_ord, expert)`.
    pub fn read_expert_record(
        &self,
        layer_ord: usize,
        expert: u32,
        buf: &mut [u8],
    ) -> Result<LinkedResident, FormatError> {
        if layer_ord >= self.layers.len() {
            return Err(FormatError::InvalidFormat(format!(
                "layer_ord {layer_ord} out of bounds ({})",
                self.layers.len()
            )));
        }
        if expert >= self.header.n_expert {
            return Err(FormatError::InvalidFormat(format!(
                "expert {expert} out of bounds ({})",
                self.header.n_expert
            )));
        }
        let flat = layer_ord
            .checked_mul(self.header.n_expert as usize)
            .and_then(|v| v.checked_add(expert as usize))
            .ok_or_else(|| FormatError::InvalidFormat("resident index overflow".into()))?;
        let entry = *self.residents.get(flat).ok_or_else(|| {
            FormatError::InvalidFormat(format!("record ({layer_ord}, {expert}) out of bounds"))
        })?;
        let need = checked_usize(entry.record_len, "resident record_len")?;
        if buf.len() != need {
            return Err(FormatError::InvalidFormat(format!(
                "record buffer length {} != expected {need}",
                buf.len()
            )));
        }
        pread_exact(&self.file, buf, entry.file_offset)?;
        Ok(entry)
    }

    pub fn verify_spot(&self, path: &Path) -> Result<VerifyReport, FormatError> {
        let start = Instant::now();
        let total = self.residents.len();
        let seed = u64::from_le_bytes(
            self.header.link_key[0..8]
                .try_into()
                .map_err(|_| FormatError::InvalidFormat("bad link_key slice".into()))?,
        );
        let samples = spot_check_indices(seed, total, DEFAULT_SPOT_SAMPLES);
        let mut max_row_bytes = 0usize;
        for spec in &self.layers {
            for role in [MatrixRole::Gate, MatrixRole::Up, MatrixRole::Down] {
                if let Some(q) = spec.matrix_type(role) {
                    let cols = spec.matrix_cols(role);
                    for layout in [
                        LayoutTag::Canonical,
                        LayoutTag::SimdYmm256,
                        LayoutTag::Warp32,
                        LayoutTag::WidenedInt8,
                    ] {
                        max_row_bytes = max_row_bytes.max(target_row_bytes(q, cols, layout)?);
                    }
                }
            }
        }
        let mut row_buf = vec![0u8; max_row_bytes];
        let mut canon_scratch = vec![0u8; max_row_bytes];

        for &flat in &samples {
            let entry = &self.residents[flat];
            let spec = &self.layers[usize::from(entry.layer_ord)];
            let expected = &self.digests[flat];
            let exp = u32::from(entry.expert);

            let g_len = spec.matrix_layout_bytes(MatrixRole::Gate, entry.layout)?;
            let u_len = spec.matrix_layout_bytes(MatrixRole::Up, entry.layout)?;

            if let Some(gt) = spec.gate_type() {
                let rbytes = target_row_bytes(gt, spec.hidden_cols(), entry.layout)?;
                let canon_rbytes = target_row_bytes(gt, spec.hidden_cols(), LayoutTag::Canonical)?;
                let arow = u64::from(anchor_row(spec.layer_id(), exp, spec.ffn_rows()));
                let off = entry.file_offset + arow * (rbytes as u64);
                pread_exact(&self.file, &mut row_buf[..rbytes], off)?;
                let got = hash_row_in_layout(
                    gt,
                    entry.layout,
                    &row_buf[..rbytes],
                    spec.hidden_cols(),
                    &mut canon_scratch[..canon_rbytes],
                )?;
                if got != expected.anchor_gate_fnv64 {
                    return Err(FormatError::IntegrityMismatch {
                        layer_id: spec.layer_id(),
                        expert: exp,
                        tier: entry.tier,
                        detail: "anchor_gate_fnv64 mismatch during spot check",
                    });
                }
            }

            {
                let ut = spec.up_type();
                let rbytes = target_row_bytes(ut, spec.hidden_cols(), entry.layout)?;
                let canon_rbytes = target_row_bytes(ut, spec.hidden_cols(), LayoutTag::Canonical)?;
                let arow = u64::from(anchor_row(spec.layer_id(), exp, spec.ffn_rows()));
                let off = entry.file_offset + g_len + arow * (rbytes as u64);
                pread_exact(&self.file, &mut row_buf[..rbytes], off)?;
                let got = hash_row_in_layout(
                    ut,
                    entry.layout,
                    &row_buf[..rbytes],
                    spec.hidden_cols(),
                    &mut canon_scratch[..canon_rbytes],
                )?;
                if got != expected.anchor_up_fnv64 {
                    return Err(FormatError::IntegrityMismatch {
                        layer_id: spec.layer_id(),
                        expert: exp,
                        tier: entry.tier,
                        detail: "anchor_up_fnv64 mismatch during spot check",
                    });
                }
            }

            {
                let dt = spec.down_type();
                let rbytes = target_row_bytes(dt, spec.ffn_rows(), entry.layout)?;
                let canon_rbytes = target_row_bytes(dt, spec.ffn_rows(), LayoutTag::Canonical)?;
                let arow = u64::from(anchor_row(spec.layer_id(), exp, spec.hidden_cols()));
                let off = entry.file_offset + g_len + u_len + arow * (rbytes as u64);
                pread_exact(&self.file, &mut row_buf[..rbytes], off)?;
                let got = hash_row_in_layout(
                    dt,
                    entry.layout,
                    &row_buf[..rbytes],
                    spec.ffn_rows(),
                    &mut canon_scratch[..canon_rbytes],
                )?;
                if got != expected.anchor_down_fnv64 {
                    return Err(FormatError::IntegrityMismatch {
                        layer_id: spec.layer_id(),
                        expert: exp,
                        tier: entry.tier,
                        detail: "anchor_down_fnv64 mismatch during spot check",
                    });
                }
            }
        }

        let elapsed_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
        Ok(VerifyReport {
            path: path.display().to_string(),
            link_key: hex_bytes(&self.header.link_key),
            full_sweep: false,
            experts_checked: samples.len(),
            elapsed_us,
        })
    }

    pub fn verify_full(&self, path: &Path) -> Result<VerifyReport, FormatError> {
        let start = Instant::now();
        let max_len = self
            .residents
            .iter()
            .map(|r| r.record_len)
            .max()
            .unwrap_or(0);
        let mut buf = vec![0u8; checked_usize(max_len, "max resident record")?];
        for (flat, entry) in self.residents.iter().enumerate() {
            let spec = &self.layers[usize::from(entry.layer_ord)];
            let expected = &self.digests[flat];
            let exp = u32::from(entry.expert);
            let need = checked_usize(entry.record_len, "resident record_len")?;
            pread_exact(&self.file, &mut buf[..need], entry.file_offset)?;
            let got = hash_expert_record_in_layout(spec, exp, entry.layout, &buf[..need])?;
            if &got != expected {
                return Err(FormatError::IntegrityMismatch {
                    layer_id: spec.layer_id(),
                    expert: exp,
                    tier: entry.tier,
                    detail: "full-store digest mismatch",
                });
            }
        }

        let elapsed_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
        Ok(VerifyReport {
            path: path.display().to_string(),
            link_key: hex_bytes(&self.header.link_key),
            full_sweep: true,
            experts_checked: self.residents.len(),
            elapsed_us,
        })
    }

    pub fn inspect(&self, path: &Path) -> K3LnkInspector {
        let mut tier_counts = TierCountInspect {
            device_bank: 0,
            host_bank: 0,
            remote_worker: 0,
            local_nvme: 0,
            widened_records: 0,
        };
        for entry in &self.residents {
            match entry.tier {
                TierKind::DeviceBank => tier_counts.device_bank += 1,
                TierKind::HostBank => tier_counts.host_bank += 1,
                TierKind::RemoteWorker => tier_counts.remote_worker += 1,
                TierKind::LocalNvme => tier_counts.local_nvme += 1,
            }
            if entry.layout == LayoutTag::WidenedInt8 {
                tier_counts.widened_records += 1;
            }
        }

        K3LnkInspector {
            kind: "k3lnk",
            path: path.display().to_string(),
            arch_id: self.header.arch_id.clone(),
            link_key: hex_bytes(&self.header.link_key),
            manifest_hash: hex_bytes(&self.header.manifest_hash),
            kernel_layout: self.header.kernel_layout.name().to_string(),
            allow_widen: self.header.allow_widen,
            nvme_direct_io: self.header.nvme_direct_io,
            has_trace: self.header.has_trace,
            n_layers: self.header.n_layers,
            n_expert: self.header.n_expert,
            spine_bytes: self.header.spine_bytes,
            bytes_per_token_top8: estimate_bytes_per_token(
                &self.layers,
                8,
                self.header.spine_bytes,
            ),
            total_file_bytes: self.header.total_file_bytes,
            tier_counts,
            workers: self
                .workers
                .iter()
                .map(|w| WorkerInspectEntry {
                    name: w.name.clone(),
                    endpoint: w.endpoint.clone(),
                    ram_bytes: w.ram_bytes,
                    us_per_pair_x100: w.us_per_pair_x100,
                    record_count: w.record_count,
                    slab_offset_in_file: w.slab_offset_in_file,
                    slab_bytes: w.slab_bytes,
                })
                .collect(),
            layers: self
                .layers
                .iter()
                .map(|l| LayerInspectEntry {
                    layer_id: l.layer_id(),
                    gate_type: l.gate_type().map(|t| t.name().to_string()),
                    up_type: l.up_type().name().to_string(),
                    down_type: l.down_type().name().to_string(),
                    hidden_cols: l.hidden_cols(),
                    ffn_rows: l.ffn_rows(),
                    canonical_record_bytes: l.canonical_record_bytes(),
                    widened_record_bytes: l.widened_record_bytes(),
                })
                .collect(),
        }
    }
}

/// Verifies a `.k3lnk` file using either `< 1 ms` 64-expert spot check or `--verify-store` full sweep.
pub fn verify_k3lnk(path: &Path, full_sweep: bool) -> Result<VerifyReport, FormatError> {
    let lnk = K3LnkFile::open(path)?;
    if full_sweep {
        lnk.verify_full(path)
    } else {
        lnk.verify_spot(path)
    }
}

/// Links a `.k3obj` store into `<cache_dir>/<link_key>.k3lnk` with atomic commit and verification.
pub fn link_k3obj_to_k3lnk(
    obj_path: &Path,
    req: &LinkRequest<'_>,
) -> Result<LinkOutcome, FormatError> {
    if req.emit_f53q
        && (req.mirror.mirror_workers || req.mirror.host_spill_bytes > 0)
        && !req.emit_worker_bins
    {
        return Err(FormatError::InvalidFormat(
            "worker mirroring or host spill requires emit_worker_bins".into(),
        ));
    }
    let obj = K3ObjFile::open(obj_path)?;
    let n_layers = obj.header().n_layers;
    let n_expert = obj.header().n_expert;
    let total_records = obj.digests().len();

    let (has_trace, trace_counts): (bool, Vec<u64>) = match req.trace_path {
        Some(tp) => {
            let summary = parse_routing_trace(tp, obj.layers(), n_expert)?;
            (true, summary.decode_counts)
        }
        None if obj.header().has_trace => (true, obj.trace_counts().to_vec()),
        None => (false, vec![0u64; total_records]),
    };

    let trace_hash = compute_trace_hash(has_trace, &trace_counts);
    let bucketed = req.rates.bucketed()?;
    let link_key = compute_link_key(
        &obj.header().manifest_hash,
        &trace_hash,
        &bucketed,
        req.budgets,
        req.workers,
        req.kernel_layout,
        req.allow_widen,
        req.nvme_direct_io,
    );
    let key_hex = hex_bytes(&link_key);
    fs::create_dir_all(req.cache_dir)?;
    let final_path = req.cache_dir.join(format!("{key_hex}.k3lnk"));

    if !req.force && final_path.is_file() {
        let lnk = K3LnkFile::open(&final_path)?;
        if lnk.header().link_key != link_key {
            return Err(FormatError::CorruptHeader {
                expected: link_key,
                actual: lnk.header().link_key,
                detail: "cached .k3lnk link_key does not match filename",
            });
        }
        if lnk.header().manifest_hash != obj.header().manifest_hash {
            return Err(FormatError::CorruptHeader {
                expected: obj.header().manifest_hash,
                actual: lnk.header().manifest_hash,
                detail: "cached .k3lnk manifest_hash does not match .k3obj",
            });
        }
        let verify = lnk.verify_spot(&final_path)?;
        let bundles = maybe_emit_f53q_bundles(&lnk, req, &key_hex)?;
        if let Some(sym) = req.symlink {
            update_symlink_atomic(&final_path, sym)?;
        }
        return Ok(LinkOutcome::CacheHit(build_link_summary_from_open(
            true,
            &final_path,
            &lnk,
            &verify,
            bundles,
        )));
    }

    let cfg = PlacementConfig {
        kernel_layout: req.kernel_layout,
        budgets: req.budgets,
        workers: req.workers,
        rates: req.rates,
        allow_widen: req.allow_widen,
        nvme_direct_io: req.nvme_direct_io,
    };
    let plan = plan_placement(obj.layers(), n_expert, &trace_counts, &cfg)?;

    let layers_bytes = (n_layers as usize)
        .checked_mul(LAYER_ENTRY_SIZE)
        .ok_or_else(|| FormatError::InvalidFormat("layers table overflow".into()))?;
    let workers_bytes = req
        .workers
        .len()
        .checked_mul(K3LNK_WORKER_ENTRY_SIZE)
        .ok_or_else(|| FormatError::InvalidFormat("workers table overflow".into()))?;
    let residents_bytes = total_records
        .checked_mul(K3LNK_RESIDENT_ENTRY_SIZE)
        .ok_or_else(|| FormatError::InvalidFormat("residents table overflow".into()))?;
    let digests_bytes = total_records
        .checked_mul(DIGEST_ENTRY_SIZE)
        .ok_or_else(|| FormatError::InvalidFormat("digests table overflow".into()))?;
    let meta_end_usize = K3LNK_HEADER_SIZE
        .checked_add(layers_bytes)
        .and_then(|v| v.checked_add(workers_bytes))
        .and_then(|v| v.checked_add(residents_bytes))
        .and_then(|v| v.checked_add(digests_bytes))
        .ok_or_else(|| FormatError::InvalidFormat("metadata tables overflow".into()))?;
    let meta_end = meta_end_usize as u64;

    let device_arena_off = checked_align_up(meta_end, 64)?;
    let device_end = device_arena_off
        .checked_add(plan.arena_sizes[TierKind::DeviceBank as usize])
        .ok_or_else(|| FormatError::InvalidFormat("device arena overflow".into()))?;
    let host_arena_off = checked_align_up(device_end, 4096)?;
    let host_end = host_arena_off
        .checked_add(plan.arena_sizes[TierKind::HostBank as usize])
        .ok_or_else(|| FormatError::InvalidFormat("host arena overflow".into()))?;
    let remote_arena_off = checked_align_up(host_end, 4096)?;
    let remote_end = remote_arena_off
        .checked_add(plan.arena_sizes[TierKind::RemoteWorker as usize])
        .ok_or_else(|| FormatError::InvalidFormat("remote arena overflow".into()))?;
    let nvme_arena_off = checked_align_up(remote_end, 4096)?;
    let total_file_bytes = nvme_arena_off
        .checked_add(plan.arena_sizes[TierKind::LocalNvme as usize])
        .ok_or_else(|| FormatError::InvalidFormat("nvme arena overflow".into()))?;

    let arena_bases = [
        device_arena_off,
        host_arena_off,
        remote_arena_off,
        nvme_arena_off,
    ];

    let pid = std::process::id();
    let tmp_path = req.cache_dir.join(format!("{key_hex}.k3lnk.tmp.{pid}"));
    let mut guard = TempFileGuard::new(tmp_path.clone());
    let mut out_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    out_file.set_len(total_file_bytes)?;

    let max_canon = obj
        .layers()
        .iter()
        .map(LayerSpec::canonical_record_bytes)
        .max()
        .unwrap_or(0);
    let max_target = obj
        .layers()
        .iter()
        .flat_map(|l| {
            [
                l.record_bytes_for_layout(LayoutTag::Canonical),
                l.record_bytes_for_layout(LayoutTag::WidenedInt8),
            ]
        })
        .max()
        .unwrap_or(0);
    let mut canon_buf = vec![0u8; checked_usize(max_canon, "max canonical record")?];
    let mut target_buf = vec![0u8; checked_usize(max_target, "max target record")?];

    let mut residents_buf = vec![0u8; residents_bytes];

    for (flat, entry) in plan.entries.iter().enumerate() {
        let lo = usize::from(entry.layer_ord);
        let exp = u32::from(entry.expert);
        let spec = &obj.layers()[lo];
        let canon_len = checked_usize(spec.canonical_record_bytes(), "canonical_record_bytes")?;
        let target_len = checked_usize(entry.record_len, "target record_len")?;

        obj.read_expert_record(lo, exp, &mut canon_buf[..canon_len])?;
        transform_expert_record(
            spec,
            &canon_buf[..canon_len],
            entry.layout,
            &mut target_buf[..target_len],
        )?;

        let recomputed =
            hash_expert_record_in_layout(spec, exp, entry.layout, &target_buf[..target_len])?;
        if recomputed != obj.digests()[flat] {
            return Err(FormatError::IntegrityMismatch {
                layer_id: spec.layer_id(),
                expert: exp,
                tier: entry.tier,
                detail: "target record failed link-time kt_trellis digest check",
            });
        }

        let abs_off = arena_bases[entry.tier as usize]
            .checked_add(entry.arena_offset)
            .ok_or_else(|| FormatError::InvalidFormat("resident offset overflow".into()))?;
        pwrite_all(&mut out_file, &target_buf[..target_len], abs_off)?;

        let rslice = &mut residents_buf
            [flat * K3LNK_RESIDENT_ENTRY_SIZE..(flat + 1) * K3LNK_RESIDENT_ENTRY_SIZE];
        rslice[0..2].copy_from_slice(&entry.layer_ord.to_le_bytes());
        rslice[2..4].copy_from_slice(&entry.expert.to_le_bytes());
        rslice[4] = entry.tier as u8;
        rslice[5] = entry.layout as u8;
        rslice[6..8].copy_from_slice(&entry.worker_index.to_le_bytes());
        rslice[8..16].copy_from_slice(&abs_off.to_le_bytes());
        rslice[16..24].copy_from_slice(&entry.record_len.to_le_bytes());
        rslice[24..32].copy_from_slice(&entry.trace_count.to_le_bytes());
    }

    let mut layers_buf = vec![0u8; layers_bytes];
    for (lo, spec) in obj.layers().iter().enumerate() {
        encode_layer_entry(
            spec,
            0,
            &mut layers_buf[lo * LAYER_ENTRY_SIZE..(lo + 1) * LAYER_ENTRY_SIZE],
        )?;
    }

    let mut workers_buf = vec![0u8; workers_bytes];
    for (wi, worker) in req.workers.iter().enumerate() {
        let wslice =
            &mut workers_buf[wi * K3LNK_WORKER_ENTRY_SIZE..(wi + 1) * K3LNK_WORKER_ENTRY_SIZE];
        write_fixed_ascii(&mut wslice[0..32], worker.name());
        write_fixed_ascii(&mut wslice[32..96], worker.endpoint());
        wslice[96..104].copy_from_slice(&worker.ram_bytes().to_le_bytes());
        wslice[104..112].copy_from_slice(&worker.us_per_pair_x100().to_le_bytes());
        let rec_cnt = u32::try_from(plan.worker_assignments[wi].records)
            .map_err(|_| FormatError::InvalidFormat("worker record count overflow".into()))?;
        wslice[112..116].copy_from_slice(&rec_cnt.to_le_bytes());
        wslice[116..120].fill(0);
        let slab_abs = remote_arena_off
            .checked_add(plan.worker_slab_offsets[wi])
            .ok_or_else(|| FormatError::InvalidFormat("worker slab offset overflow".into()))?;
        wslice[120..128].copy_from_slice(&slab_abs.to_le_bytes());
    }

    let mut digests_buf = vec![0u8; digests_bytes];
    for (idx, digest) in obj.digests().iter().enumerate() {
        encode_digest_entry(
            digest,
            &mut digests_buf[idx * DIGEST_ENTRY_SIZE..(idx + 1) * DIGEST_ENTRY_SIZE],
        )?;
    }

    let mut flags = 0u8;
    if req.allow_widen {
        flags |= FLAG_ALLOW_WIDEN;
    }
    if req.nvme_direct_io {
        flags |= FLAG_NVME_DIRECT_IO;
    }
    if has_trace {
        flags |= FLAG_HAS_TRACE;
    }

    let mut hdr = [0u8; K3LNK_HEADER_SIZE];
    hdr[0..8].copy_from_slice(K3LNK_MAGIC);
    hdr[8..40].copy_from_slice(&link_key);
    hdr[40..72].copy_from_slice(&obj.header().manifest_hash);
    write_fixed_ascii(&mut hdr[72..104], &obj.header().arch_id);
    hdr[104..108].copy_from_slice(&n_layers.to_le_bytes());
    hdr[108..112].copy_from_slice(&n_expert.to_le_bytes());
    let nw_u32 = u32::try_from(req.workers.len())
        .map_err(|_| FormatError::InvalidFormat("worker count overflow".into()))?;
    hdr[112..116].copy_from_slice(&nw_u32.to_le_bytes());
    hdr[116] = req.kernel_layout as u8;
    hdr[117] = flags;
    hdr[118..120].fill(0);
    hdr[120..128].copy_from_slice(&obj.header().spine_bytes.to_le_bytes());
    hdr[128..136].copy_from_slice(&device_arena_off.to_le_bytes());
    hdr[136..144].copy_from_slice(&host_arena_off.to_le_bytes());
    hdr[144..152].copy_from_slice(&remote_arena_off.to_le_bytes());
    hdr[152..160].copy_from_slice(&nvme_arena_off.to_le_bytes());
    hdr[160..168].copy_from_slice(&total_file_bytes.to_le_bytes());

    let layers_off = K3LNK_HEADER_SIZE as u64;
    let workers_off = layers_off + layers_bytes as u64;
    let residents_off = workers_off + workers_bytes as u64;
    let digests_off = residents_off + residents_bytes as u64;

    pwrite_all(&mut out_file, &hdr, 0)?;
    pwrite_all(&mut out_file, &layers_buf, layers_off)?;
    if !workers_buf.is_empty() {
        pwrite_all(&mut out_file, &workers_buf, workers_off)?;
    }
    pwrite_all(&mut out_file, &residents_buf, residents_off)?;
    pwrite_all(&mut out_file, &digests_buf, digests_off)?;

    out_file.sync_all()?;
    drop(out_file);
    fs::rename(&tmp_path, &final_path)?;
    guard.disarm();
    sync_dir(req.cache_dir)?;

    let lnk = K3LnkFile::open(&final_path)?;
    let verify = lnk.verify_spot(&final_path)?;
    let bundles = maybe_emit_f53q_bundles(&lnk, req, &key_hex)?;
    if let Some(sym) = req.symlink {
        update_symlink_atomic(&final_path, sym)?;
    }

    Ok(LinkOutcome::Linked(LinkSummary {
        cache_hit: false,
        k3lnk_path: final_path.display().to_string(),
        link_key: key_hex,
        manifest_hash: hex_bytes(&obj.header().manifest_hash),
        kernel_layout: req.kernel_layout.name().to_string(),
        total_file_bytes,
        device_records: plan.stats.device_records,
        device_bytes: plan.stats.device_bytes,
        host_records: plan.stats.host_records,
        host_bytes: plan.stats.host_bytes,
        device_widened_records: plan.stats.device_widened_records,
        host_widened_records: plan.stats.host_widened_records,
        remote_records: plan.stats.remote_records,
        remote_bytes: plan.stats.remote_bytes,
        nvme_records: plan.stats.nvme_records,
        nvme_bytes: plan.stats.nvme_bytes,
        verify_experts_checked: verify.experts_checked,
        verify_elapsed_us: verify.elapsed_us,
        worker_bundles: bundles,
    }))
}

fn transform_expert_record(
    spec: &LayerSpec,
    canonical: &[u8],
    layout: LayoutTag,
    dst: &mut [u8],
) -> Result<(), FormatError> {
    let cg = checked_usize(spec.gate_bytes(), "gate_bytes")?;
    let cu = checked_usize(spec.up_bytes(), "up_bytes")?;
    let cd = checked_usize(spec.down_bytes(), "down_bytes")?;

    let tg = checked_usize(
        spec.matrix_layout_bytes(MatrixRole::Gate, layout)?,
        "target gate",
    )?;
    let tu = checked_usize(
        spec.matrix_layout_bytes(MatrixRole::Up, layout)?,
        "target up",
    )?;
    let td = checked_usize(
        spec.matrix_layout_bytes(MatrixRole::Down, layout)?,
        "target down",
    )?;

    if let Some(gt) = spec.gate_type() {
        transform_matrix_from_canonical(
            gt,
            &canonical[..cg],
            spec.hidden_cols(),
            spec.ffn_rows(),
            layout,
            &mut dst[..tg],
        )?;
    }
    transform_matrix_from_canonical(
        spec.up_type(),
        &canonical[cg..cg + cu],
        spec.hidden_cols(),
        spec.ffn_rows(),
        layout,
        &mut dst[tg..tg + tu],
    )?;
    transform_matrix_from_canonical(
        spec.down_type(),
        &canonical[cg + cu..cg + cu + cd],
        spec.ffn_rows(),
        spec.hidden_cols(),
        layout,
        &mut dst[tg + tu..tg + tu + td],
    )?;
    Ok(())
}

fn maybe_emit_f53q_bundles(
    lnk: &K3LnkFile,
    req: &LinkRequest<'_>,
    key_hex: &str,
) -> Result<Vec<WorkerBundlePaths>, FormatError> {
    if !req.emit_f53q || lnk.workers().is_empty() {
        return Ok(Vec::new());
    }
    let dir_name = if req.mirror.mirror_workers || req.mirror.host_spill_bytes > 0 {
        format!(
            "{key_hex}.workers.m{}_s{:x}",
            u8::from(req.mirror.mirror_workers),
            req.mirror.host_spill_bytes
        )
    } else {
        format!("{key_hex}.workers")
    };
    let out_dir = req.cache_dir.join(dir_name);
    emit_f53q_bundles(
        &lnk.file,
        lnk.header(),
        lnk.layers(),
        lnk.workers(),
        lnk.residents(),
        &out_dir,
        req.emit_worker_bins,
        req.mirror,
    )
}

fn build_link_summary_from_open(
    cache_hit: bool,
    path: &Path,
    lnk: &K3LnkFile,
    verify: &VerifyReport,
    worker_bundles: Vec<WorkerBundlePaths>,
) -> LinkSummary {
    let mut device_records = 0usize;
    let mut device_bytes = 0u64;
    let mut host_records = 0usize;
    let mut host_bytes = 0u64;
    let mut device_widened_records = 0usize;
    let mut host_widened_records = 0usize;
    let mut remote_records = 0usize;
    let mut remote_bytes = 0u64;
    let mut nvme_records = 0usize;
    let mut nvme_bytes = 0u64;

    for e in lnk.residents() {
        match e.tier {
            TierKind::DeviceBank => {
                device_records += 1;
                device_bytes += e.record_len;
                if e.layout == LayoutTag::WidenedInt8 {
                    device_widened_records += 1;
                }
            }
            TierKind::HostBank => {
                host_records += 1;
                host_bytes += e.record_len;
                if e.layout == LayoutTag::WidenedInt8 {
                    host_widened_records += 1;
                }
            }
            TierKind::RemoteWorker => {
                remote_records += 1;
                remote_bytes += e.record_len;
            }
            TierKind::LocalNvme => {
                nvme_records += 1;
                nvme_bytes += e.record_len;
            }
        }
    }

    LinkSummary {
        cache_hit,
        k3lnk_path: path.display().to_string(),
        link_key: hex_bytes(&lnk.header().link_key),
        manifest_hash: hex_bytes(&lnk.header().manifest_hash),
        kernel_layout: lnk.header().kernel_layout.name().to_string(),
        total_file_bytes: lnk.header().total_file_bytes,
        device_records,
        device_bytes,
        host_records,
        host_bytes,
        device_widened_records,
        host_widened_records,
        remote_records,
        remote_bytes,
        nvme_records,
        nvme_bytes,
        verify_experts_checked: verify.experts_checked,
        verify_elapsed_us: verify.elapsed_us,
        worker_bundles,
    }
}

fn update_symlink_atomic(target: &Path, symlink_path: &Path) -> Result<(), FormatError> {
    if let Some(parent) = symlink_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let abs_target = fs::canonicalize(target).unwrap_or_else(|_| PathBuf::from(target));
    #[cfg(unix)]
    {
        let pid = std::process::id();
        let name = symlink_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("current.k3lnk");
        let tmp = symlink_path.with_file_name(format!("{name}.symtmp.{pid}"));
        let _ = fs::remove_file(&tmp);
        std::os::unix::fs::symlink(&abs_target, &tmp)?;
        fs::rename(&tmp, symlink_path)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (abs_target, symlink_path);
        Ok(())
    }
}
