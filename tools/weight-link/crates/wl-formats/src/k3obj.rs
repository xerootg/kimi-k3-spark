use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};

use serde::Serialize;
use wl_core::{ExpertDigest, LayerSpec, LayoutTag, checked_align_up, estimate_bytes_per_token};
use wl_trellis::hash_expert_record_in_layout;

use crate::FormatError;
use crate::binary::{
    DIGEST_ENTRY_SIZE, LAYER_ENTRY_SIZE, TempFileGuard, checked_usize, decode_digest_entry,
    decode_layer_entry, encode_digest_entry, encode_layer_entry, hex_bytes,
    normalize_fixed_ascii_32, pread_exact, pwrite_all, read_fixed_ascii, read_u32_le, read_u64_le,
    sync_dir, write_fixed_ascii,
};
use crate::gguf::discover_gguf_model;
use crate::trace::parse_routing_trace;

pub const K3OBJ_MAGIC: &[u8; 8] = b"K3OBJ\x00\x01\x00";
pub const K3OBJ_HEADER_SIZE: usize = 192;
pub const K3OBJ_RECORDS_ALIGN: u64 = 64;

/// Parsed header of a canonical Pass A `.k3obj` store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct K3ObjHeader {
    pub arch_id: String,
    pub n_layers: u32,
    pub n_expert: u32,
    pub has_trace: bool,
    pub spine_bytes: u64,
    pub layers_offset: u64,
    pub digests_offset: u64,
    pub trace_offset: u64,
    pub records_offset: u64,
    pub total_file_bytes: u64,
    pub manifest_hash: [u8; 32],
}

/// Summary returned after packing GGUF shards into a `.k3obj` canonical store.
#[derive(Debug, Clone, Serialize)]
pub struct PackSummary {
    pub out_path: String,
    pub arch_id: String,
    pub n_layers: u32,
    pub n_expert: u32,
    pub spine_bytes: u64,
    pub bytes_per_token_top8: u64,
    pub total_file_bytes: u64,
    pub has_trace: bool,
    pub decode_trace_selections: u64,
    pub manifest_hash: String,
}

/// Structured inspection DTO for `.k3obj`.
#[derive(Debug, Clone, Serialize)]
pub struct K3ObjInspector {
    pub kind: &'static str,
    pub path: String,
    pub arch_id: String,
    pub n_layers: u32,
    pub n_expert: u32,
    pub spine_bytes: u64,
    pub bytes_per_token_top8: u64,
    pub total_file_bytes: u64,
    pub has_trace: bool,
    pub manifest_hash: String,
    pub layers: Vec<LayerInspectEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerInspectEntry {
    pub layer_id: u32,
    pub gate_type: Option<String>,
    pub up_type: String,
    pub down_type: String,
    pub hidden_cols: u32,
    pub ffn_rows: u32,
    pub canonical_record_bytes: u64,
    pub widened_record_bytes: u64,
}

/// Open handle to a verified `.k3obj` store header and metadata tables.
#[derive(Debug)]
pub struct K3ObjFile {
    file: File,
    header: K3ObjHeader,
    layers: Vec<LayerSpec>,
    layer_record_bases: Vec<u64>,
    digests: Vec<ExpertDigest>,
    trace_counts: Vec<u64>,
}

impl K3ObjFile {
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < K3OBJ_HEADER_SIZE as u64 {
            return Err(FormatError::InvalidFormat("short .k3obj header".into()));
        }
        let mut hdr = [0u8; K3OBJ_HEADER_SIZE];
        pread_exact(&file, &mut hdr, 0)?;
        if &hdr[0..8] != K3OBJ_MAGIC {
            return Err(FormatError::InvalidFormat("bad .k3obj magic".into()));
        }

        let arch_id = read_fixed_ascii(&hdr[8..40]);
        let n_layers = read_u32_le(&hdr[40..44])?;
        let n_expert = read_u32_le(&hdr[44..48])?;
        let flags = read_u32_le(&hdr[48..52])?;
        let has_trace = (flags & 1) != 0;
        let spine_bytes = read_u64_le(&hdr[56..64])?;
        let layers_offset = read_u64_le(&hdr[64..72])?;
        let digests_offset = read_u64_le(&hdr[72..80])?;
        let trace_offset = read_u64_le(&hdr[80..88])?;
        let records_offset = read_u64_le(&hdr[88..96])?;
        let total_file_bytes = read_u64_le(&hdr[96..104])?;
        let mut manifest_hash = [0u8; 32];
        manifest_hash.copy_from_slice(&hdr[104..136]);

        if n_layers == 0 || n_expert == 0 {
            return Err(FormatError::InvalidFormat(
                ".k3obj declares zero layers or experts".into(),
            ));
        }
        if total_file_bytes != file_len {
            return Err(FormatError::InvalidFormat(format!(
                ".k3obj file size mismatch: header declares {total_file_bytes}, actual {file_len}"
            )));
        }

        let total_records = (n_layers as usize)
            .checked_mul(n_expert as usize)
            .ok_or_else(|| FormatError::InvalidFormat(".k3obj record count overflow".into()))?;
        let layers_bytes = (n_layers as usize)
            .checked_mul(LAYER_ENTRY_SIZE)
            .ok_or_else(|| FormatError::InvalidFormat(".k3obj layer table overflow".into()))?;
        let digests_bytes = total_records
            .checked_mul(DIGEST_ENTRY_SIZE)
            .ok_or_else(|| FormatError::InvalidFormat(".k3obj digest table overflow".into()))?;
        let trace_bytes = if has_trace {
            total_records
                .checked_mul(8)
                .ok_or_else(|| FormatError::InvalidFormat(".k3obj trace table overflow".into()))?
        } else {
            0
        };

        let layers_end = validate_table_span(layers_offset, layers_bytes as u64, total_file_bytes)?;
        let digests_end =
            validate_table_span(digests_offset, digests_bytes as u64, total_file_bytes)?;
        if digests_offset < layers_end {
            return Err(FormatError::InvalidFormat(
                ".k3obj digest table overlaps layer table".into(),
            ));
        }
        let meta_end = if has_trace {
            let trace_end =
                validate_table_span(trace_offset, trace_bytes as u64, total_file_bytes)?;
            if trace_offset < digests_end {
                return Err(FormatError::InvalidFormat(
                    ".k3obj trace table overlaps digest table".into(),
                ));
            }
            trace_end
        } else {
            digests_end
        };
        if records_offset < meta_end || records_offset > total_file_bytes {
            return Err(FormatError::InvalidFormat(
                ".k3obj records offset overlaps metadata tables or exceeds EOF".into(),
            ));
        }

        let mut layers_buf = vec![0u8; layers_bytes];
        pread_exact(&file, &mut layers_buf, layers_offset)?;
        let mut layers = Vec::with_capacity(n_layers as usize);
        let mut layer_record_bases = Vec::with_capacity(n_layers as usize);
        let mut seen_layers = BTreeSet::new();
        for chunk in layers_buf.as_chunks::<LAYER_ENTRY_SIZE>().0 {
            let (spec, rec_base) = decode_layer_entry(chunk)?;
            if !seen_layers.insert(spec.layer_id()) {
                return Err(FormatError::InvalidFormat(format!(
                    "duplicate layer {} in .k3obj",
                    spec.layer_id()
                )));
            }
            let span = spec
                .canonical_record_bytes()
                .checked_mul(u64::from(n_expert))
                .ok_or_else(|| FormatError::InvalidFormat("layer record span overflow".into()))?;
            if rec_base < records_offset
                || rec_base
                    .checked_add(span)
                    .is_none_or(|end| end > total_file_bytes)
            {
                return Err(FormatError::InvalidFormat(format!(
                    "layer {} records span out of .k3obj bounds",
                    spec.layer_id()
                )));
            }
            layers.push(spec);
            layer_record_bases.push(rec_base);
        }

        let mut digests_buf = vec![0u8; digests_bytes];
        pread_exact(&file, &mut digests_buf, digests_offset)?;
        let expected_manifest = compute_manifest_hash(
            &arch_id,
            n_layers,
            n_expert,
            spine_bytes,
            &layers_buf,
            &digests_buf,
        );
        if expected_manifest != manifest_hash {
            return Err(FormatError::CorruptHeader {
                expected: expected_manifest,
                actual: manifest_hash,
                detail: ".k3obj manifest_hash mismatch",
            });
        }

        let mut digests = Vec::with_capacity(total_records);
        for chunk in digests_buf.as_chunks::<DIGEST_ENTRY_SIZE>().0 {
            digests.push(decode_digest_entry(chunk)?);
        }

        let mut trace_counts = vec![0u64; total_records];
        if has_trace {
            let mut trace_buf = vec![0u8; trace_bytes];
            pread_exact(&file, &mut trace_buf, trace_offset)?;
            for (dst, chunk) in trace_counts.iter_mut().zip(trace_buf.as_chunks::<8>().0) {
                *dst = read_u64_le(chunk)?;
            }
        }

        let header = K3ObjHeader {
            arch_id,
            n_layers,
            n_expert,
            has_trace,
            spine_bytes,
            layers_offset,
            digests_offset,
            trace_offset,
            records_offset,
            total_file_bytes,
            manifest_hash,
        };

        Ok(Self {
            file,
            header,
            layers,
            layer_record_bases,
            digests,
            trace_counts,
        })
    }

    pub const fn header(&self) -> &K3ObjHeader {
        &self.header
    }

    pub fn layers(&self) -> &[LayerSpec] {
        &self.layers
    }

    pub fn digests(&self) -> &[ExpertDigest] {
        &self.digests
    }

    pub fn trace_counts(&self) -> &[u64] {
        &self.trace_counts
    }

    /// Reads one canonical `(gate | up | down)` record from `.k3obj` into `buf`.
    pub fn read_expert_record(
        &self,
        layer_ord: usize,
        expert: u32,
        buf: &mut [u8],
    ) -> Result<(), FormatError> {
        let spec = self.layers.get(layer_ord).ok_or_else(|| {
            FormatError::InvalidFormat(format!("layer_ord {layer_ord} out of bounds"))
        })?;
        if expert >= self.header.n_expert {
            return Err(FormatError::InvalidFormat(format!(
                "expert {expert} out of bounds ({})",
                self.header.n_expert
            )));
        }
        let need = checked_usize(spec.canonical_record_bytes(), "canonical_record_bytes")?;
        if buf.len() != need {
            return Err(FormatError::InvalidFormat(format!(
                "record buffer length {} != expected {need}",
                buf.len()
            )));
        }
        let off = self.layer_record_bases[layer_ord]
            .checked_add(u64::from(expert) * spec.canonical_record_bytes())
            .ok_or_else(|| FormatError::InvalidFormat("expert record offset overflow".into()))?;
        pread_exact(&self.file, buf, off)?;
        Ok(())
    }

    pub fn inspect(&self, path: &Path) -> K3ObjInspector {
        K3ObjInspector {
            kind: "k3obj",
            path: path.display().to_string(),
            arch_id: self.header.arch_id.clone(),
            n_layers: self.header.n_layers,
            n_expert: self.header.n_expert,
            spine_bytes: self.header.spine_bytes,
            bytes_per_token_top8: estimate_bytes_per_token(
                &self.layers,
                8,
                self.header.spine_bytes,
            ),
            total_file_bytes: self.header.total_file_bytes,
            has_trace: self.header.has_trace,
            manifest_hash: hex_bytes(&self.header.manifest_hash),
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

/// Packs GGUF shards (plus optional binary routing trace) into a canonical `.k3obj` store.
pub fn pack_gguf_to_k3obj(
    gguf_first_shard: &Path,
    out_path: &Path,
    trace_path: Option<&Path>,
) -> Result<PackSummary, FormatError> {
    let model = discover_gguf_model(gguf_first_shard)?;
    let arch_id = normalize_fixed_ascii_32(&model.arch_id);
    let n_layers = u32::try_from(model.layers.len())
        .map_err(|_| FormatError::InvalidFormat("layer count overflow".into()))?;
    let specs: Vec<LayerSpec> = model.layers.iter().map(|l| l.spec.clone()).collect();
    let total_records = model
        .layers
        .len()
        .checked_mul(model.n_expert as usize)
        .ok_or_else(|| FormatError::InvalidFormat("expert count overflow".into()))?;

    let (has_trace, trace_counts, decode_trace_selections) = match trace_path {
        Some(tp) => {
            let summary = parse_routing_trace(tp, &specs, model.n_expert)?;
            (true, summary.decode_counts, summary.decode_selections)
        }
        None => (false, vec![0u64; total_records], 0u64),
    };

    let layers_offset = K3OBJ_HEADER_SIZE as u64;
    let layers_bytes = (n_layers as usize)
        .checked_mul(LAYER_ENTRY_SIZE)
        .ok_or_else(|| FormatError::InvalidFormat("layers table overflow".into()))?;
    let digests_offset = layers_offset
        .checked_add(layers_bytes as u64)
        .ok_or_else(|| FormatError::InvalidFormat("digests offset overflow".into()))?;
    let digests_bytes = total_records
        .checked_mul(DIGEST_ENTRY_SIZE)
        .ok_or_else(|| FormatError::InvalidFormat("digests table overflow".into()))?;
    let trace_offset = digests_offset
        .checked_add(digests_bytes as u64)
        .ok_or_else(|| FormatError::InvalidFormat("trace offset overflow".into()))?;
    let trace_bytes = if has_trace {
        total_records
            .checked_mul(8)
            .ok_or_else(|| FormatError::InvalidFormat("trace table overflow".into()))?
    } else {
        0
    };
    let records_offset = checked_align_up(
        trace_offset
            .checked_add(trace_bytes as u64)
            .ok_or_else(|| FormatError::InvalidFormat("records offset overflow".into()))?,
        K3OBJ_RECORDS_ALIGN,
    )?;

    let mut layer_bases = Vec::with_capacity(model.layers.len());
    let mut cursor = records_offset;
    let mut max_record = 0usize;
    for l in &model.layers {
        layer_bases.push(cursor);
        let rec_usize = checked_usize(l.spec.canonical_record_bytes(), "record size")?;
        max_record = max_record.max(rec_usize);
        let layer_span = l
            .spec
            .canonical_record_bytes()
            .checked_mul(u64::from(model.n_expert))
            .ok_or_else(|| FormatError::InvalidFormat("layer span overflow".into()))?;
        cursor = cursor
            .checked_add(layer_span)
            .ok_or_else(|| FormatError::InvalidFormat(".k3obj total size overflow".into()))?;
    }
    let total_file_bytes = cursor;

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp_path = temp_path_beside(out_path);
    let mut guard = TempFileGuard::new(tmp_path.clone());
    let mut out_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    out_file.set_len(total_file_bytes)?;

    let mut shard_handles = BTreeMap::<PathBuf, File>::new();
    for l in &model.layers {
        if let Some(ref g) = l.gate
            && !shard_handles.contains_key(&g.shard_path)
        {
            shard_handles.insert(g.shard_path.clone(), File::open(&g.shard_path)?);
        }
        if !shard_handles.contains_key(&l.up.shard_path) {
            shard_handles.insert(l.up.shard_path.clone(), File::open(&l.up.shard_path)?);
        }
        if !shard_handles.contains_key(&l.down.shard_path) {
            shard_handles.insert(l.down.shard_path.clone(), File::open(&l.down.shard_path)?);
        }
    }

    let mut rec_buf = vec![0u8; max_record];
    let mut digests = Vec::with_capacity(total_records);

    for (lo, layer) in model.layers.iter().enumerate() {
        let rlen = checked_usize(layer.spec.canonical_record_bytes(), "record length")?;
        let gs = checked_usize(layer.spec.gate_bytes(), "gate bytes")?;
        let us = checked_usize(layer.spec.up_bytes(), "up bytes")?;
        let ds = checked_usize(layer.spec.down_bytes(), "down bytes")?;
        let base_out = layer_bases[lo];

        for exp in 0..model.n_expert {
            let rec = &mut rec_buf[..rlen];
            if let Some(ref g) = layer.gate {
                let gf = shard_handles.get(&g.shard_path).ok_or_else(|| {
                    FormatError::InvalidFormat("missing open gate shard handle".into())
                })?;
                pread_exact(
                    gf,
                    &mut rec[..gs],
                    g.data_offset + u64::from(exp) * g.expert_bytes,
                )?;
            }
            let uf = shard_handles
                .get(&layer.up.shard_path)
                .ok_or_else(|| FormatError::InvalidFormat("missing open up shard handle".into()))?;
            pread_exact(
                uf,
                &mut rec[gs..gs + us],
                layer.up.data_offset + u64::from(exp) * layer.up.expert_bytes,
            )?;

            let df = shard_handles.get(&layer.down.shard_path).ok_or_else(|| {
                FormatError::InvalidFormat("missing open down shard handle".into())
            })?;
            pread_exact(
                df,
                &mut rec[gs + us..gs + us + ds],
                layer.down.data_offset + u64::from(exp) * layer.down.expert_bytes,
            )?;

            let digest = hash_expert_record_in_layout(&layer.spec, exp, LayoutTag::Canonical, rec)?;
            digests.push(digest);
            pwrite_all(
                &mut out_file,
                rec,
                base_out + u64::from(exp) * layer.spec.canonical_record_bytes(),
            )?;
        }
    }

    let mut layers_buf = vec![0u8; layers_bytes];
    for (lo, (layer, &rec_base)) in model.layers.iter().zip(layer_bases.iter()).enumerate() {
        let start = lo * LAYER_ENTRY_SIZE;
        encode_layer_entry(
            &layer.spec,
            rec_base,
            &mut layers_buf[start..start + LAYER_ENTRY_SIZE],
        )?;
    }

    let mut digests_buf = vec![0u8; digests_bytes];
    for (idx, digest) in digests.iter().enumerate() {
        let start = idx * DIGEST_ENTRY_SIZE;
        encode_digest_entry(digest, &mut digests_buf[start..start + DIGEST_ENTRY_SIZE])?;
    }

    let manifest_hash = compute_manifest_hash(
        &arch_id,
        n_layers,
        model.n_expert,
        model.spine_bytes,
        &layers_buf,
        &digests_buf,
    );

    let mut hdr = [0u8; K3OBJ_HEADER_SIZE];
    hdr[0..8].copy_from_slice(K3OBJ_MAGIC);
    write_fixed_ascii(&mut hdr[8..40], &arch_id);
    hdr[40..44].copy_from_slice(&n_layers.to_le_bytes());
    hdr[44..48].copy_from_slice(&model.n_expert.to_le_bytes());
    hdr[48..52].copy_from_slice(&(u32::from(has_trace)).to_le_bytes());
    hdr[52..56].fill(0);
    hdr[56..64].copy_from_slice(&model.spine_bytes.to_le_bytes());
    hdr[64..72].copy_from_slice(&layers_offset.to_le_bytes());
    hdr[72..80].copy_from_slice(&digests_offset.to_le_bytes());
    hdr[80..88].copy_from_slice(&trace_offset.to_le_bytes());
    hdr[88..96].copy_from_slice(&records_offset.to_le_bytes());
    hdr[96..104].copy_from_slice(&total_file_bytes.to_le_bytes());
    hdr[104..136].copy_from_slice(&manifest_hash);

    pwrite_all(&mut out_file, &hdr, 0)?;
    pwrite_all(&mut out_file, &layers_buf, layers_offset)?;
    pwrite_all(&mut out_file, &digests_buf, digests_offset)?;
    if has_trace {
        let mut trace_buf = vec![0u8; trace_bytes];
        for (dst, &count) in trace_buf
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(trace_counts.iter())
        {
            dst.copy_from_slice(&count.to_le_bytes());
        }
        pwrite_all(&mut out_file, &trace_buf, trace_offset)?;
    }

    out_file.sync_all()?;
    drop(out_file);
    fs::rename(&tmp_path, out_path)?;
    guard.disarm();
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        sync_dir(parent)?;
    }

    Ok(PackSummary {
        out_path: out_path.display().to_string(),
        arch_id,
        n_layers,
        n_expert: model.n_expert,
        spine_bytes: model.spine_bytes,
        bytes_per_token_top8: estimate_bytes_per_token(&specs, 8, model.spine_bytes),
        total_file_bytes,
        has_trace,
        decode_trace_selections,
        manifest_hash: hex_bytes(&manifest_hash),
    })
}

fn compute_manifest_hash(
    arch_id: &str,
    n_layers: u32,
    n_expert: u32,
    spine_bytes: u64,
    layers_buf: &[u8],
    digests_buf: &[u8],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"K3OBJ-v1");
    h.update(&(arch_id.len() as u32).to_le_bytes());
    h.update(arch_id.as_bytes());
    h.update(&n_layers.to_le_bytes());
    h.update(&n_expert.to_le_bytes());
    h.update(&spine_bytes.to_le_bytes());
    h.update(layers_buf);
    h.update(digests_buf);
    *h.finalize().as_bytes()
}

fn validate_table_span(off: u64, len: u64, total: u64) -> Result<u64, FormatError> {
    if off < K3OBJ_HEADER_SIZE as u64 {
        return Err(FormatError::InvalidFormat(
            ".k3obj table overlaps header".into(),
        ));
    }
    let end = off
        .checked_add(len)
        .filter(|&e| e <= total)
        .ok_or_else(|| FormatError::InvalidFormat(".k3obj table exceeds file bounds".into()))?;
    Ok(end)
}

fn temp_path_beside(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("store.k3obj");
    target.with_file_name(format!("{name}.tmp.{pid}"))
}
