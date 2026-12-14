use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use wl_core::LayerSpec;

use crate::FormatError;

const MAX_TRACE_IDS_PER_RECORD: usize = 1 << 20;

/// Aggregated expert selection counts imported from a binary routing trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceSummary {
    pub decode_counts: Vec<u64>,
    pub total_records: u64,
    pub decode_selections: u64,
    pub bad_records: u64,
    pub truncated_tail: bool,
}

/// Parses a binary routing trace (`<i32 layer, i32 n_ids, i32 kind>` + `i32[n_ids]`).
///
/// Only decode fills (`kind` 0 or 1) drive placement hotness, matching `trace_hist.py`.
/// Stops gracefully on a partially flushed trailing record at EOF.
pub fn parse_routing_trace(
    path: &Path,
    layers: &[LayerSpec],
    n_expert: u32,
) -> Result<TraceSummary, FormatError> {
    let total = layers
        .len()
        .checked_mul(n_expert as usize)
        .ok_or_else(|| FormatError::InvalidFormat("trace table size overflow".into()))?;
    let mut decode_counts = vec![0u64; total];
    let mut layer_map = BTreeMap::new();
    for (lo, l) in layers.iter().enumerate() {
        layer_map.insert(l.layer_id(), lo);
    }

    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut hdr = [0u8; 12];
    let mut payload = Vec::<u8>::new();
    let mut total_records = 0u64;
    let mut decode_selections = 0u64;
    let mut bad_records = 0u64;
    let mut truncated_tail = false;

    loop {
        let got = read_up_to(&mut reader, &mut hdr)?;
        if got == 0 {
            break;
        }
        if got < hdr.len() {
            truncated_tail = true;
            break;
        }
        let layer_raw = i32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let n_ids_raw = i32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let kind = i32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);

        if !(0..=3).contains(&kind) || n_ids_raw <= 0 {
            return Err(FormatError::InvalidFormat(format!(
                "corrupt routing trace record header: layer={layer_raw} n_ids={n_ids_raw} kind={kind}"
            )));
        }
        let n_ids = n_ids_raw as usize;
        if n_ids > MAX_TRACE_IDS_PER_RECORD {
            return Err(FormatError::InvalidFormat(format!(
                "routing trace n_ids {n_ids} exceeds limit"
            )));
        }

        let need = n_ids * 4;
        if payload.len() < need {
            payload.resize(need, 0);
        }
        let got_payload = read_up_to(&mut reader, &mut payload[..need])?;
        if got_payload < need {
            truncated_tail = true;
            break;
        }

        total_records += 1;
        if kind != 0 && kind != 1 {
            continue;
        }

        let Ok(layer_id) = u32::try_from(layer_raw) else {
            bad_records += 1;
            continue;
        };
        let Some(&lo) = layer_map.get(&layer_id) else {
            continue;
        };

        for chunk in payload[..need].as_chunks::<4>().0 {
            let exp_raw = i32::from_le_bytes(*chunk);
            if exp_raw < 0 || (exp_raw as u32) >= n_expert {
                bad_records += 1;
            } else {
                let idx = lo * (n_expert as usize) + (exp_raw as usize);
                decode_counts[idx] = decode_counts[idx].saturating_add(1);
                decode_selections = decode_selections.saturating_add(1);
            }
        }
    }

    Ok(TraceSummary {
        decode_counts,
        total_records,
        decode_selections,
        bad_records,
        truncated_tail,
    })
}

fn read_up_to<R: Read>(r: &mut R, buf: &mut [u8]) -> std::io::Result<usize> {
    let mut read = 0usize;
    while read < buf.len() {
        match r.read(&mut buf[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err),
        }
    }
    Ok(read)
}
