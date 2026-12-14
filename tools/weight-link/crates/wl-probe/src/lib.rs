//! Bounded startup hardware probe cached per host fingerprint.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::hint::black_box;
use std::io::{self, Write};
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::net::{TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use wl_core::{CoreError, HardwareRates, QuantType, WorkerSpec};
use wl_formats::{FormatError, load_probe_snapshot, save_probe_snapshot};
use wl_trellis::{TrellisError, dot_trellis_row_i8, ffi_row_bytes};

pub use wl_formats::{ProbeSnapshot, SerializableRates, WorkerRttSample};

#[derive(Debug)]
pub enum ProbeError {
    Io(io::Error),
    Core(CoreError),
    Trellis(TrellisError),
    Format(FormatError),
    InvalidConfig(&'static str),
}

impl From<io::Error> for ProbeError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<CoreError> for ProbeError {
    fn from(value: CoreError) -> Self {
        Self::Core(value)
    }
}

impl From<TrellisError> for ProbeError {
    fn from(value: TrellisError) -> Self {
        Self::Trellis(value)
    }
}

impl From<FormatError> for ProbeError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

impl fmt::Display for ProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "probe I/O error: {err}"),
            Self::Core(err) => err.fmt(f),
            Self::Trellis(err) => err.fmt(f),
            Self::Format(err) => err.fmt(f),
            Self::InvalidConfig(msg) => write!(f, "invalid probe configuration: {msg}"),
        }
    }
}

impl std::error::Error for ProbeError {}

/// Parameters bounding startup probe duration and buffer footprint.
#[derive(Debug, Clone)]
pub struct ProbeConfig {
    pub ram_buf_bytes: usize,
    pub nvme_probe_bytes: usize,
    pub decode_rows: usize,
    pub device_bus_gb_s_override: Option<f64>,
    pub force: bool,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            ram_buf_bytes: 16 * 1024 * 1024,
            nvme_probe_bytes: 8 * 1024 * 1024,
            decode_rows: 128,
            device_bus_gb_s_override: None,
            force: false,
        }
    }
}

/// Loads or executes the startup hardware probe cached per host fingerprint.
pub fn probe_or_load(cache_dir: &Path, cfg: &ProbeConfig) -> Result<ProbeSnapshot, ProbeError> {
    if cfg.ram_buf_bytes < 4096 || cfg.nvme_probe_bytes < 4096 || cfg.decode_rows == 0 {
        return Err(ProbeError::InvalidConfig(
            "probe sizes must be >= 4096 bytes and >= 1 row",
        ));
    }

    if let Some(dev_override) = cfg.device_bus_gb_s_override
        && (!dev_override.is_finite() || dev_override < 0.0)
    {
        return Err(ProbeError::Core(CoreError::InvalidRate {
            field: "device_bus_gb_s",
        }));
    }

    fs::create_dir_all(cache_dir)?;
    let (fp_hex, os_arch, kernel_release, logical_cpus, mem_total_gib) = host_fingerprint();
    let fp16 = &fp_hex[..16.min(fp_hex.len())];
    let cache_path = cache_dir.join(format!("hw_probe_{fp16}.json"));

    if !cfg.force
        && let Some(mut cached) = load_probe_snapshot(&cache_path, &fp_hex)
    {
        if let Some(dev_override) = cfg.device_bus_gb_s_override {
            cached.rates.device_bus_gb_s = dev_override;
        }
        cached.cache_hit = true;
        return Ok(cached);
    }

    let started = Instant::now();
    let (host_seq_gb_s, host_gather_gb_s) = measure_ram_bandwidth(cfg.ram_buf_bytes);
    let nvme_rand_gb_s = measure_nvme_random_read(cache_dir, cfg.nvme_probe_bytes)?;
    let (iq3_single_gb_s, iq3_all_gb_s) =
        measure_trellis_decode(QuantType::Iq3Kt, cfg.decode_rows, logical_cpus)?;
    let (iq4_single_gb_s, iq4_all_gb_s) =
        measure_trellis_decode(QuantType::Iq4Kt, cfg.decode_rows, logical_cpus)?;

    let device_bus_gb_s = cfg.device_bus_gb_s_override.unwrap_or(0.0).max(0.0);
    let rates = HardwareRates {
        device_bus_gb_s,
        host_seq_gb_s,
        host_gather_gb_s,
        nvme_rand_gb_s,
        iq3_single_gb_s,
        iq3_all_gb_s,
        iq4_single_gb_s,
        iq4_all_gb_s,
    };
    rates.validate()?;

    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let snapshot = ProbeSnapshot {
        fingerprint_hex: fp_hex,
        cache_hit: false,
        os_arch,
        kernel_release,
        logical_cpus,
        mem_total_gib,
        probe_ms: elapsed_ms,
        rates: SerializableRates::from(&rates),
    };

    save_probe_snapshot(&cache_path, &snapshot)?;
    Ok(snapshot)
}

/// Measures non-blocking TCP connect RTT for configured workers (skipped when offline).
pub fn probe_worker_rtts(workers: &[WorkerSpec], timeout: Duration) -> Vec<WorkerRttSample> {
    workers
        .iter()
        .map(|w| {
            let connect_us = w
                .endpoint()
                .to_socket_addrs()
                .ok()
                .and_then(|mut addrs| addrs.next())
                .and_then(|addr| {
                    let t0 = Instant::now();
                    TcpStream::connect_timeout(&addr, timeout)
                        .ok()
                        .map(|_| u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX))
                });
            WorkerRttSample {
                name: w.name().to_string(),
                endpoint: w.endpoint().to_string(),
                connect_us,
            }
        })
        .collect()
}

fn measure_ram_bandwidth(buf_bytes: usize) -> (f64, f64) {
    let mut src = vec![0xA5_u8; buf_bytes];
    for (i, b) in src.iter_mut().enumerate() {
        *b = (i.wrapping_mul(29) ^ (i >> 7)) as u8;
    }
    let mut dst = vec![0_u8; buf_bytes];

    // Warm up caches & pages
    dst.copy_from_slice(&src);
    black_box(&dst);

    let seq_iters = 4usize;
    let t0 = Instant::now();
    for _ in 0..seq_iters {
        dst.copy_from_slice(&src);
        black_box(dst[buf_bytes / 2]);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let seq_gb_s = ((buf_bytes * seq_iters) as f64) / dt / 1e9;

    // 64-byte cache-line gather reads across heap buffer
    let lines = (buf_bytes / 64).max(1);
    let n_reads = lines.min(65_536);
    let mut acc = 0u64;
    let t1 = Instant::now();
    let mut idx = 1usize;
    for _ in 0..n_reads {
        idx = (idx.wrapping_mul(1103515245).wrapping_add(12345)) % lines;
        let off = idx * 64;
        acc ^= u64::from_le_bytes([
            src[off],
            src[off + 1],
            src[off + 2],
            src[off + 3],
            src[off + 4],
            src[off + 5],
            src[off + 6],
            src[off + 7],
        ]);
    }
    black_box(acc);
    let gdt = t1.elapsed().as_secs_f64().max(1e-6);
    let gather_gb_s = ((n_reads * 64) as f64) / gdt / 1e9;

    (seq_gb_s, gather_gb_s)
}

struct AutoRemoveFile(PathBuf);
impl Drop for AutoRemoveFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn measure_nvme_random_read(dir: &Path, probe_bytes: usize) -> Result<f64, ProbeError> {
    let pid = std::process::id();
    let tmp = dir.join(format!(".wl_nvme_probe.{pid}.tmp"));
    let _cleanup = AutoRemoveFile(tmp.clone());

    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .read(true)
        .truncate(true)
        .open(&tmp)?;

    let chunk = vec![0x5Au8; 64 * 1024];
    let mut remaining = probe_bytes;
    while remaining > 0 {
        let take = remaining.min(chunk.len());
        f.write_all(&chunk[..take])?;
        remaining -= take;
    }
    f.sync_all()?;

    let read_size = 4096usize.min(probe_bytes);
    let mut rbuf = vec![0u8; read_size];
    let slots = (probe_bytes / read_size).max(1);
    let n_reads = 64usize;

    let t0 = Instant::now();
    let mut s = 17usize;
    for _ in 0..n_reads {
        s = (s.wrapping_mul(131).wrapping_add(7)) % slots;
        let off = (s * read_size) as u64;
        pread_probe(&f, &mut rbuf, off)?;
        black_box(rbuf[0]);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    Ok(((n_reads * read_size) as f64) / dt / 1e9)
}

fn measure_trellis_decode(
    quant: QuantType,
    decode_rows: usize,
    logical_cpus: usize,
) -> Result<(f64, f64), ProbeError> {
    let ncols = 4096_u32;
    let rbytes = ffi_row_bytes(quant, ncols)?;
    let total_bytes = rbytes * decode_rows;
    let mut mat = vec![0u8; total_bytes];
    for r in 0..decode_rows {
        let off = r * rbytes;
        mat[off..off + 4].copy_from_slice(&0.02_f32.to_le_bytes());
        for (i, b) in mat[off + 4..off + rbytes].iter_mut().enumerate() {
            *b = ((r.wrapping_mul(19)) ^ (i.wrapping_mul(11))) as u8;
        }
    }
    let q8: Vec<i8> = (0..ncols).map(|i| ((i % 63) as i8) - 31).collect();

    // Warm one pass
    let mut acc = 0i64;
    for r in 0..decode_rows.min(16) {
        acc = acc.wrapping_add(dot_trellis_row_i8(
            quant,
            &mat[r * rbytes..(r + 1) * rbytes],
            ncols,
            &q8,
        )?);
    }
    black_box(acc);

    let t0 = Instant::now();
    let mut s_acc = 0i64;
    for r in 0..decode_rows {
        s_acc = s_acc.wrapping_add(dot_trellis_row_i8(
            quant,
            &mat[r * rbytes..(r + 1) * rbytes],
            ncols,
            &q8,
        )?);
    }
    black_box(s_acc);
    let single_dt = t0.elapsed().as_secs_f64().max(1e-6);
    let single_gb_s = (total_bytes as f64) / single_dt / 1e9;

    let threads = logical_cpus.max(1).min(decode_rows).min(16);
    if threads <= 1 {
        return Ok((single_gb_s, single_gb_s));
    }

    let t1 = Instant::now();
    let mat_ref = &mat;
    let q8_ref = &q8;
    std::thread::scope(|scope| {
        let chunk_rows = decode_rows.div_ceil(threads);
        for tid in 0..threads {
            let start = tid * chunk_rows;
            let end = ((tid + 1) * chunk_rows).min(decode_rows);
            if start >= end {
                continue;
            }
            scope.spawn(move || {
                let mut local = 0i64;
                for r in start..end {
                    if let Ok(v) = dot_trellis_row_i8(
                        quant,
                        &mat_ref[r * rbytes..(r + 1) * rbytes],
                        ncols,
                        q8_ref,
                    ) {
                        local = local.wrapping_add(v);
                    }
                }
                black_box(local);
            });
        }
    });
    let all_dt = t1.elapsed().as_secs_f64().max(1e-6);
    let all_gb_s = (total_bytes as f64) / all_dt / 1e9;
    Ok((single_gb_s, all_gb_s.max(single_gb_s)))
}

fn host_fingerprint() -> (String, String, String, usize, u64) {
    let os_arch = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let kernel_release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".into());
    let logical_cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let mem_total_gib = read_mem_total_gib();

    let mut h = blake3::Hasher::new();
    h.update(b"WL-HOST-FP-v1");
    h.update(os_arch.as_bytes());
    h.update(b"|");
    h.update(kernel_release.as_bytes());
    h.update(&logical_cpus.to_le_bytes());
    h.update(&mem_total_gib.to_le_bytes());
    let fp = h.finalize().to_hex().to_string();
    (fp, os_arch, kernel_release, logical_cpus, mem_total_gib)
}

fn read_mem_total_gib() -> u64 {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            return kb / (1024 * 1024);
        }
    }
    0
}

fn pread_probe(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(unix))]
    {
        let mut h = file;
        h.seek(SeekFrom::Start(offset))?;
        h.read_exact(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_writes_and_reuses_host_fingerprint_cache() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let cfg = ProbeConfig {
            ram_buf_bytes: 256 * 1024,
            nvme_probe_bytes: 128 * 1024,
            decode_rows: 4,
            device_bus_gb_s_override: Some(120.0),
            force: false,
        };
        let first = probe_or_load(dir.path(), &cfg)?;
        assert!(!first.cache_hit);
        assert!(first.rates.host_seq_gb_s > 0.0);
        assert!(first.rates.nvme_rand_gb_s > 0.0);
        assert!(first.rates.iq3_single_gb_s > 0.0);
        assert!(first.rates.iq4_single_gb_s > 0.0);
        assert_eq!(first.rates.device_bus_gb_s, 120.0);

        let second = probe_or_load(dir.path(), &cfg)?;
        assert!(second.cache_hit);
        assert_eq!(first.fingerprint_hex, second.fingerprint_hex);
        Ok(())
    }
}
