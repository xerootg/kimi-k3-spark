use std::fs::{self, File};
use std::io;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::FormatError;

pub const MAX_STRING_BYTES: usize = 4096;

/// Drops the temporary file on drop unless explicitly disarmed after atomic rename.
#[derive(Debug)]
pub struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    pub fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    pub fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

pub fn read_u16_le(slice: &[u8]) -> Result<u16, FormatError> {
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_| FormatError::InvalidFormat("short u16 slice".into()))?;
    Ok(u16::from_le_bytes(arr))
}

pub fn read_u32_le(slice: &[u8]) -> Result<u32, FormatError> {
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| FormatError::InvalidFormat("short u32 slice".into()))?;
    Ok(u32::from_le_bytes(arr))
}

pub fn read_u64_le(slice: &[u8]) -> Result<u64, FormatError> {
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| FormatError::InvalidFormat("short u64 slice".into()))?;
    Ok(u64::from_le_bytes(arr))
}

pub fn normalize_fixed_ascii_32(value: &str) -> String {
    let mut buf = [0u8; 32];
    write_fixed_ascii(&mut buf, value);
    read_fixed_ascii(&buf)
}

pub fn write_fixed_ascii(dst: &mut [u8], value: &str) {
    dst.fill(0);
    let n = value.len().min(dst.len());
    dst[..n].copy_from_slice(&value.as_bytes()[..n]);
}

pub fn read_fixed_ascii(src: &[u8]) -> String {
    let end = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    String::from_utf8_lossy(&src[..end]).into_owned()
}

pub fn pread_exact(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        let mut handle = file;
        handle.seek(SeekFrom::Start(offset))?;
        handle.read_exact(buf)
    }
}

pub fn pwrite_all(file: &mut File, buf: &[u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        file.write_all_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(buf)
    }
}

pub fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        let handle = File::open(dir)?;
        handle.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

pub fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn checked_usize(val: u64, what: &str) -> Result<usize, FormatError> {
    usize::try_from(val)
        .map_err(|_| FormatError::InvalidFormat(format!("{what} exceeds host address space")))
}

pub const LAYER_ENTRY_SIZE: usize = 80;
pub const DIGEST_ENTRY_SIZE: usize = 48;

pub fn encode_layer_entry(
    spec: &wl_core::LayerSpec,
    aux_offset: u64,
    out: &mut [u8],
) -> Result<(), FormatError> {
    if out.len() != LAYER_ENTRY_SIZE {
        return Err(FormatError::InvalidFormat("bad layer entry length".into()));
    }
    let gate_id = spec
        .gate_type()
        .map_or(u32::MAX, wl_core::QuantType::as_u32);
    out[0..4].copy_from_slice(&spec.layer_id().to_le_bytes());
    out[4..8].copy_from_slice(&gate_id.to_le_bytes());
    out[8..12].copy_from_slice(&spec.up_type().as_u32().to_le_bytes());
    out[12..16].copy_from_slice(&spec.down_type().as_u32().to_le_bytes());
    out[16..20].copy_from_slice(&spec.hidden_cols().to_le_bytes());
    out[20..24].copy_from_slice(&spec.ffn_rows().to_le_bytes());
    out[24..32].copy_from_slice(&spec.gate_bytes().to_le_bytes());
    out[32..40].copy_from_slice(&spec.up_bytes().to_le_bytes());
    out[40..48].copy_from_slice(&spec.down_bytes().to_le_bytes());
    out[48..56].copy_from_slice(&spec.canonical_record_bytes().to_le_bytes());
    out[56..64].copy_from_slice(&spec.widened_record_bytes().to_le_bytes());
    out[64..72].copy_from_slice(&aux_offset.to_le_bytes());
    out[72..80].fill(0);
    Ok(())
}

pub fn decode_layer_entry(src: &[u8]) -> Result<(wl_core::LayerSpec, u64), FormatError> {
    if src.len() != LAYER_ENTRY_SIZE {
        return Err(FormatError::InvalidFormat("bad layer entry length".into()));
    }
    let layer_id = read_u32_le(&src[0..4])?;
    let gate_raw = read_u32_le(&src[4..8])?;
    let gate_type = if gate_raw == u32::MAX {
        None
    } else {
        Some(wl_core::QuantType::from_u32(gate_raw)?)
    };
    let up_type = wl_core::QuantType::from_u32(read_u32_le(&src[8..12])?)?;
    let down_type = wl_core::QuantType::from_u32(read_u32_le(&src[12..16])?)?;
    let hidden_cols = read_u32_le(&src[16..20])?;
    let ffn_rows = read_u32_le(&src[20..24])?;
    let spec = wl_core::LayerSpec::new(
        layer_id,
        gate_type,
        up_type,
        down_type,
        hidden_cols,
        ffn_rows,
    )?;

    if read_u64_le(&src[24..32])? != spec.gate_bytes()
        || read_u64_le(&src[32..40])? != spec.up_bytes()
        || read_u64_le(&src[40..48])? != spec.down_bytes()
        || read_u64_le(&src[48..56])? != spec.canonical_record_bytes()
        || read_u64_le(&src[56..64])? != spec.widened_record_bytes()
    {
        return Err(FormatError::InvalidFormat(format!(
            "layer {layer_id} stored byte sizes disagree with geometry"
        )));
    }
    let aux_offset = read_u64_le(&src[64..72])?;
    Ok((spec, aux_offset))
}

pub fn encode_digest_entry(
    digest: &wl_core::ExpertDigest,
    out: &mut [u8],
) -> Result<(), FormatError> {
    if out.len() != DIGEST_ENTRY_SIZE {
        return Err(FormatError::InvalidFormat("bad digest entry length".into()));
    }
    out[0..8].copy_from_slice(&digest.gate_fnv64.to_le_bytes());
    out[8..16].copy_from_slice(&digest.up_fnv64.to_le_bytes());
    out[16..24].copy_from_slice(&digest.down_fnv64.to_le_bytes());
    out[24..32].copy_from_slice(&digest.anchor_gate_fnv64.to_le_bytes());
    out[32..40].copy_from_slice(&digest.anchor_up_fnv64.to_le_bytes());
    out[40..48].copy_from_slice(&digest.anchor_down_fnv64.to_le_bytes());
    Ok(())
}

pub fn decode_digest_entry(src: &[u8]) -> Result<wl_core::ExpertDigest, FormatError> {
    if src.len() != DIGEST_ENTRY_SIZE {
        return Err(FormatError::InvalidFormat("bad digest entry length".into()));
    }
    Ok(wl_core::ExpertDigest {
        gate_fnv64: read_u64_le(&src[0..8])?,
        up_fnv64: read_u64_le(&src[8..16])?,
        down_fnv64: read_u64_le(&src[16..24])?,
        anchor_gate_fnv64: read_u64_le(&src[24..32])?,
        anchor_up_fnv64: read_u64_le(&src[32..40])?,
        anchor_down_fnv64: read_u64_le(&src[40..48])?,
    })
}
