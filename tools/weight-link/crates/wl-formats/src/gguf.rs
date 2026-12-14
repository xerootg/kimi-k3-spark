use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use wl_core::{LayerSpec, MatrixRole, QuantType, checked_align_up};

use crate::FormatError;
use crate::binary::MAX_STRING_BYTES;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_KV_COUNT: u64 = 1_000_000;
const MAX_TENSOR_COUNT: u64 = 1_000_000;
const MAX_ARRAY_SKIP: u64 = 16_000_000;

/// Byte range of one expert-stack tensor inside a GGUF shard file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardTensorSlice {
    pub shard_path: PathBuf,
    pub data_offset: u64,
    pub n_bytes: u64,
    pub expert_bytes: u64,
}

/// Discovered routed MoE layer with exact shard offsets for `gate`, `up`, and `down`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredLayer {
    pub spec: LayerSpec,
    pub gate: Option<ShardTensorSlice>,
    pub up: ShardTensorSlice,
    pub down: ShardTensorSlice,
}

/// Result of scanning a single or split GGUF checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredModel {
    pub arch_id: String,
    pub n_expert: u32,
    pub spine_bytes: u64,
    pub layers: Vec<DiscoveredLayer>,
}

struct PartialLayer {
    gate: Option<(ShardTensorSlice, QuantType, [u32; 3])>,
    up: Option<(ShardTensorSlice, QuantType, [u32; 3])>,
    down: Option<(ShardTensorSlice, QuantType, [u32; 3])>,
}

/// Resolves either a standalone `.gguf` file or all split shards matching `*-00001-of-NNNNN.gguf`.
pub fn resolve_shards(first_shard: &Path) -> Result<Vec<PathBuf>, FormatError> {
    if !first_shard.is_file() {
        return Err(FormatError::InvalidFormat(format!(
            "GGUF file does not exist: {}",
            first_shard.display()
        )));
    }
    let Some(name) = first_shard.file_name().and_then(|s| s.to_str()) else {
        return Ok(vec![first_shard.to_path_buf()]);
    };
    let Some((prefix, total)) = parse_split_shard_name(name) else {
        return Ok(vec![first_shard.to_path_buf()]);
    };
    let parent = first_shard.parent().unwrap_or_else(|| Path::new("."));
    let mut shards = Vec::with_capacity(total as usize);
    for idx in 1..=total {
        let candidate = parent.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
        if !candidate.is_file() {
            return Err(FormatError::InvalidFormat(format!(
                "missing GGUF shard {}",
                candidate.display()
            )));
        }
        shards.push(candidate);
    }
    Ok(shards)
}

/// Parses headers across all shards of a GGUF model and validates all routed MoE layers.
pub fn discover_gguf_model(first_shard: &Path) -> Result<DiscoveredModel, FormatError> {
    let shards = resolve_shards(first_shard)?;
    let mut arch_id: Option<String> = None;
    let mut spine_bytes = 0u64;
    let mut raw_layers: BTreeMap<u32, PartialLayer> = BTreeMap::new();

    for shard_path in &shards {
        parse_one_shard(shard_path, &mut arch_id, &mut spine_bytes, &mut raw_layers)?;
    }

    if raw_layers.is_empty() {
        return Err(FormatError::InvalidFormat(
            "no blk.<L>.ffn_(gate|up|down)_exps.weight tensors found in GGUF".into(),
        ));
    }

    let mut global_n_expert: Option<u32> = None;
    let mut layers = Vec::with_capacity(raw_layers.len());

    for (layer_id, part) in raw_layers {
        let Some((up_slice, up_ty, up_dims)) = part.up else {
            return Err(FormatError::InvalidFormat(format!(
                "layer {layer_id} missing ffn_up_exps.weight"
            )));
        };
        let Some((down_slice, down_ty, down_dims)) = part.down else {
            return Err(FormatError::InvalidFormat(format!(
                "layer {layer_id} missing ffn_down_exps.weight"
            )));
        };

        let hidden_cols = up_dims[0];
        let ffn_rows = up_dims[1];
        let nx = up_dims[2];
        if nx == 0 {
            return Err(FormatError::InvalidFormat(format!(
                "layer {layer_id} has zero experts"
            )));
        }
        match global_n_expert {
            Some(prev) if prev != nx => {
                return Err(FormatError::InvalidFormat(format!(
                    "layer {layer_id} expert count {nx} differs from {prev}"
                )));
            }
            None => global_n_expert = Some(nx),
            _ => {}
        }

        if down_dims != [ffn_rows, hidden_cols, nx] {
            return Err(FormatError::InvalidFormat(format!(
                "layer {layer_id} ffn_down_exps dims {:?} do not transpose ffn_up_exps [{hidden_cols}, {ffn_rows}, {nx}]",
                down_dims
            )));
        }

        let (gate_ty, gate_slice) = match part.gate {
            Some((gs, gty, gdims)) => {
                if gdims != [hidden_cols, ffn_rows, nx] {
                    return Err(FormatError::InvalidFormat(format!(
                        "layer {layer_id} ffn_gate_exps dims {:?} differ from ffn_up_exps [{hidden_cols}, {ffn_rows}, {nx}]",
                        gdims
                    )));
                }
                (Some(gty), Some(gs))
            }
            None => (None, None),
        };

        let spec = LayerSpec::new(layer_id, gate_ty, up_ty, down_ty, hidden_cols, ffn_rows)?;
        if up_slice.expert_bytes != spec.up_bytes()
            || down_slice.expert_bytes != spec.down_bytes()
            || gate_slice
                .as_ref()
                .is_some_and(|g| g.expert_bytes != spec.gate_bytes())
        {
            return Err(FormatError::InvalidFormat(format!(
                "layer {layer_id} computed expert byte sizes do not match tensor size"
            )));
        }

        layers.push(DiscoveredLayer {
            spec,
            gate: gate_slice,
            up: up_slice,
            down: down_slice,
        });
    }

    let n_expert = global_n_expert
        .ok_or_else(|| FormatError::InvalidFormat("no routed expert count found".into()))?;
    Ok(DiscoveredModel {
        arch_id: arch_id.unwrap_or_else(|| "unknown".into()),
        n_expert,
        spine_bytes,
        layers,
    })
}

fn parse_split_shard_name(name: &str) -> Option<(&str, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    let (left, total_str) = stem.rsplit_once("-of-")?;
    if total_str.len() != 5 {
        return None;
    }
    let total: u32 = total_str.parse().ok()?;
    let (prefix, idx_str) = left.rsplit_once('-')?;
    if idx_str.len() != 5 || idx_str != "00001" || total == 0 {
        return None;
    }
    Some((prefix, total))
}

struct PendingTensor {
    name: String,
    dims: Vec<u64>,
    quant: QuantType,
    rel_offset: u64,
}

fn parse_one_shard(
    shard_path: &Path,
    arch_id: &mut Option<String>,
    spine_bytes: &mut u64,
    raw_layers: &mut BTreeMap<u32, PartialLayer>,
) -> Result<(), FormatError> {
    let file = File::open(shard_path)?;
    let file_len = file.metadata()?.len();
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(FormatError::InvalidFormat(format!(
            "{}: not a GGUF file",
            shard_path.display()
        )));
    }
    let version = read_u32_stream(&mut r)?;
    if version != 2 && version != 3 {
        return Err(FormatError::InvalidFormat(format!(
            "{}: unsupported GGUF version {version}",
            shard_path.display()
        )));
    }
    let n_tensors = read_u64_stream(&mut r)?;
    let n_kv = read_u64_stream(&mut r)?;
    if n_tensors > MAX_TENSOR_COUNT || n_kv > MAX_KV_COUNT {
        return Err(FormatError::InvalidFormat(format!(
            "{}: header counts exceed bounds",
            shard_path.display()
        )));
    }

    let mut alignment: u64 = 32;
    for _ in 0..n_kv {
        let key = read_gguf_string(&mut r)?;
        let val_ty = read_u32_stream(&mut r)?;
        match key.as_str() {
            "general.alignment" => {
                let parsed = read_gguf_uint_scalar(&mut r, val_ty)?;
                if parsed == 0 || (parsed & (parsed - 1)) != 0 {
                    return Err(FormatError::InvalidFormat(format!(
                        "{}: invalid non-power-of-two general.alignment {parsed}",
                        shard_path.display()
                    )));
                }
                alignment = parsed;
            }
            "general.architecture" if val_ty == 8 => {
                let val = read_gguf_string(&mut r)?;
                if arch_id.is_none() {
                    *arch_id = Some(val);
                }
            }
            _ => skip_gguf_value(&mut r, val_ty, 0)?,
        }
    }

    let mut pending = Vec::with_capacity((n_tensors as usize).min(4096));
    for _ in 0..n_tensors {
        let name = read_gguf_string(&mut r)?;
        let n_dims = read_u32_stream(&mut r)?;
        if n_dims == 0 || n_dims > 4 {
            return Err(FormatError::InvalidFormat(format!(
                "tensor '{name}' has invalid rank {n_dims}"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64_stream(&mut r)?);
        }
        let ty_id = read_u32_stream(&mut r)?;
        let quant = QuantType::from_u32(ty_id)?;
        let rel_offset = read_u64_stream(&mut r)?;
        pending.push(PendingTensor {
            name,
            dims,
            quant,
            rel_offset,
        });
    }

    let cursor = r.stream_position()?;
    let data_start = checked_align_up(cursor, alignment)?;

    for t in pending {
        let ne0 = u32::try_from(t.dims[0]).map_err(|_| {
            FormatError::InvalidFormat(format!("tensor '{}' ne0 overflows u32", t.name))
        })?;
        let row_bytes = t.quant.row_bytes(ne0)?;
        let nrows = t.dims[1..]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FormatError::InvalidFormat("tensor row product overflow".into()))?;
        let n_bytes = row_bytes
            .checked_mul(nrows)
            .ok_or_else(|| FormatError::InvalidFormat("tensor byte size overflow".into()))?;
        let data_offset = data_start
            .checked_add(t.rel_offset)
            .ok_or_else(|| FormatError::InvalidFormat("tensor offset overflow".into()))?;
        let end_off = data_offset
            .checked_add(n_bytes)
            .ok_or_else(|| FormatError::InvalidFormat("tensor end overflow".into()))?;
        if end_off > file_len {
            return Err(FormatError::InvalidFormat(format!(
                "{}: tensor '{}' extends past EOF ({end_off} > {file_len})",
                shard_path.display(),
                t.name
            )));
        }

        if let Some((layer_id, role)) = parse_routed_expert_name(&t.name) {
            if t.dims.len() != 3 || t.dims[2] == 0 {
                return Err(FormatError::InvalidFormat(format!(
                    "routed expert tensor '{}' must be non-empty 3D",
                    t.name
                )));
            }
            let d0 = u32::try_from(t.dims[0])
                .map_err(|_| FormatError::InvalidFormat("expert dim0 overflow".into()))?;
            let d1 = u32::try_from(t.dims[1])
                .map_err(|_| FormatError::InvalidFormat("expert dim1 overflow".into()))?;
            let nx = u32::try_from(t.dims[2])
                .map_err(|_| FormatError::InvalidFormat("expert count overflow".into()))?;
            if n_bytes % u64::from(nx) != 0 {
                return Err(FormatError::InvalidFormat(format!(
                    "tensor '{}' bytes {n_bytes} not divisible by {nx}",
                    t.name
                )));
            }
            let slice = ShardTensorSlice {
                shard_path: shard_path.to_path_buf(),
                data_offset,
                n_bytes,
                expert_bytes: n_bytes / u64::from(nx),
            };
            let entry = raw_layers.entry(layer_id).or_insert(PartialLayer {
                gate: None,
                up: None,
                down: None,
            });
            let slot = match role {
                MatrixRole::Gate => &mut entry.gate,
                MatrixRole::Up => &mut entry.up,
                MatrixRole::Down => &mut entry.down,
            };
            if slot.is_some() {
                return Err(FormatError::InvalidFormat(format!(
                    "duplicate expert tensor '{}'",
                    t.name
                )));
            }
            *slot = Some((slice, t.quant, [d0, d1, nx]));
        } else {
            *spine_bytes = spine_bytes.saturating_add(n_bytes);
        }
    }

    Ok(())
}

fn parse_routed_expert_name(name: &str) -> Option<(u32, MatrixRole)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, tail) = rest.split_once('.')?;
    let layer_id: u32 = layer_str.parse().ok()?;
    let role = match tail {
        "ffn_gate_exps.weight" => MatrixRole::Gate,
        "ffn_up_exps.weight" => MatrixRole::Up,
        "ffn_down_exps.weight" => MatrixRole::Down,
        _ => return None,
    };
    Some((layer_id, role))
}

fn read_u32_stream<R: Read>(r: &mut R) -> Result<u32, FormatError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_stream<R: Read>(r: &mut R) -> Result<u64, FormatError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string<R: Read + Seek>(r: &mut R) -> Result<String, FormatError> {
    let len = read_u64_stream(r)?;
    let bounded = usize::try_from(len)
        .map_err(|_| FormatError::InvalidFormat("GGUF string length overflow".into()))?;
    if bounded > MAX_STRING_BYTES {
        let mut head = vec![0u8; 64];
        r.read_exact(&mut head)?;
        let skip = i64::try_from(len - 64)
            .map_err(|_| FormatError::InvalidFormat("GGUF string seek overflow".into()))?;
        r.seek(SeekFrom::Current(skip))?;
        return Ok(String::from_utf8_lossy(&head).into_owned());
    }
    let mut buf = vec![0u8; bounded];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_gguf_uint_scalar<R: Read>(r: &mut R, ty: u32) -> Result<u64, FormatError> {
    match ty {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(u64::from(b[0]))
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(u64::from(u16::from_le_bytes(b)))
        }
        4 => Ok(u64::from(read_u32_stream(r)?)),
        10 => read_u64_stream(r),
        _ => Err(FormatError::InvalidFormat(format!(
            "expected unsigned integer GGUF KV scalar, got type {ty}"
        ))),
    }
}

fn gguf_scalar_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, ty: u32, depth: usize) -> Result<(), FormatError> {
    if depth > 4 {
        return Err(FormatError::InvalidFormat(
            "GGUF nested array too deep".into(),
        ));
    }
    if let Some(sz) = gguf_scalar_size(ty) {
        let skip = i64::try_from(sz)
            .map_err(|_| FormatError::InvalidFormat("scalar skip overflow".into()))?;
        r.seek(SeekFrom::Current(skip))?;
        return Ok(());
    }
    match ty {
        8 => {
            let len = read_u64_stream(r)?;
            let skip = i64::try_from(len)
                .map_err(|_| FormatError::InvalidFormat("string skip overflow".into()))?;
            r.seek(SeekFrom::Current(skip))?;
            Ok(())
        }
        9 => {
            let elem_ty = read_u32_stream(r)?;
            let n = read_u64_stream(r)?;
            if n > MAX_ARRAY_SKIP {
                return Err(FormatError::InvalidFormat(
                    "GGUF array exceeds limit".into(),
                ));
            }
            if let Some(sz) = gguf_scalar_size(elem_ty) {
                let bytes = n
                    .checked_mul(sz)
                    .and_then(|v| i64::try_from(v).ok())
                    .ok_or_else(|| FormatError::InvalidFormat("array skip overflow".into()))?;
                r.seek(SeekFrom::Current(bytes))?;
            } else {
                for _ in 0..n {
                    skip_gguf_value(r, elem_ty, depth + 1)?;
                }
            }
            Ok(())
        }
        _ => Err(FormatError::InvalidFormat(format!(
            "unknown GGUF metadata value type {ty}"
        ))),
    }
}
