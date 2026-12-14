//! Standalone Pass B CLI (`weight-link`) for packing, probing, linking, verifying,
//! and inspecting `.k3obj` and `.k3lnk` stores.

use std::env;
use std::ffi::OsString;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::time::Duration;

use serde::Serialize;
use wl_core::{CoreError, HardwareRates, KernelLayout, TierBudgets, WorkerSpec};
use wl_formats::{
    FormatError, K3LNK_MAGIC, K3LnkFile, K3OBJ_MAGIC, K3ObjFile, LinkOutcome, LinkRequest,
    LinkSummary, PackSummary, VerifyReport, WorkerMirrorConfig, link_k3obj_to_k3lnk,
    pack_gguf_to_k3obj, verify_k3lnk,
};
use wl_probe::{
    ProbeConfig, ProbeError, ProbeSnapshot, WorkerRttSample, probe_or_load, probe_worker_rtts,
};

/// Errors produced by CLI parsing or subcommand execution.
#[derive(Debug)]
pub enum CliError {
    Usage(String),
    Core(CoreError),
    Format(FormatError),
    Probe(ProbeError),
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl From<CoreError> for CliError {
    fn from(value: CoreError) -> Self {
        Self::Core(value)
    }
}

impl From<FormatError> for CliError {
    fn from(value: FormatError) -> Self {
        Self::Format(value)
    }
}

impl From<ProbeError> for CliError {
    fn from(value: ProbeError) -> Self {
        Self::Probe(value)
    }
}

impl From<std::io::Error> for CliError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for CliError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(msg) => write!(f, "{msg}\n\n{HELP_TEXT}"),
            Self::Core(err) => err.fmt(f),
            Self::Format(err) => err.fmt(f),
            Self::Probe(err) => err.fmt(f),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Json(err) => write!(f, "JSON serialization error: {err}"),
        }
    }
}

impl std::error::Error for CliError {}

const HELP_TEXT: &str = "\
Usage:
  weight-link pack --gguf <first.gguf> --out <store.k3obj> [--trace <trace.bin>] [--json]
  weight-link probe --cache-dir <dir> [--force] [--device-bus-gb-s <f64>] [--json]
  weight-link link --obj <store.k3obj> --cache-dir <dir> [--device-mib <u64>] [--host-mib <u64>]
                   [--worker <name=host:port:ram_mib[:us_per_pair]>]... [--trace <trace.bin>]
                   [--kernel-layout canonical|ymm256|warp32] [--allow-widen] [--nvme-direct-io]
                   [--emit-f53q] [--emit-worker-bins] [--mirror-workers]
                   [--host-spill-mib <u64>] [--symlink <path>]
                   [--device-bus-gb-s <f64>] [--offline] [--force] [--json]
  weight-link verify <store.k3lnk> [--verify-store] [--json]
  weight-link inspect <store.k3obj|store.k3lnk> [--json]";

pub fn run_from_env() -> Result<String, CliError> {
    let args: Vec<String> = env::args_os()
        .skip(1)
        .map(os_to_string)
        .collect::<Result<_, _>>()?;
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    run_args(&refs)
}

fn os_to_string(s: OsString) -> Result<String, CliError> {
    s.into_string()
        .map_err(|bad| CliError::Usage(format!("non-UTF-8 argument: {}", bad.to_string_lossy())))
}

/// Executes a parsed argument slice (without binary name `argv[0]`) and returns formatted output.
pub fn run_args(args: &[&str]) -> Result<String, CliError> {
    let Some((&cmd, rest)) = args.split_first() else {
        return Err(CliError::Usage("missing subcommand".into()));
    };
    match cmd {
        "-h" | "--help" | "help" => Ok(HELP_TEXT.to_string()),
        "-V" | "--version" => Ok(format!("weight-link {}", env!("CARGO_PKG_VERSION"))),
        "pack" => cmd_pack(rest),
        "probe" => cmd_probe(rest),
        "link" => cmd_link(rest, ProbeConfig::default()),
        "verify" => cmd_verify(rest),
        "inspect" => cmd_inspect(rest),
        other => Err(CliError::Usage(format!("unknown subcommand '{other}'"))),
    }
}

/// Internal entry point allowing fast deterministic probe sizing inside tests.
pub fn run_args_with_probe_cfg(args: &[&str], probe_cfg: ProbeConfig) -> Result<String, CliError> {
    let Some((&cmd, rest)) = args.split_first() else {
        return Err(CliError::Usage("missing subcommand".into()));
    };
    match cmd {
        "link" => cmd_link(rest, probe_cfg),
        _ => run_args(args),
    }
}

#[derive(Serialize)]
struct LinkJsonOutput<'a> {
    outcome: &'a LinkOutcome,
    worker_rtts: Vec<WorkerRttSample>,
}

fn cmd_pack(args: &[&str]) -> Result<String, CliError> {
    let mut gguf: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut trace: Option<PathBuf> = None;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--gguf" => gguf = Some(PathBuf::from(next_val(args, &mut i, "--gguf")?)),
            "--out" => out = Some(PathBuf::from(next_val(args, &mut i, "--out")?)),
            "--trace" => trace = Some(PathBuf::from(next_val(args, &mut i, "--trace")?)),
            "--json" => json = true,
            flag => return Err(CliError::Usage(format!("unknown flag '{flag}' for pack"))),
        }
        i += 1;
    }

    let gguf_path = gguf.ok_or_else(|| CliError::Usage("pack requires --gguf <path>".into()))?;
    let out_path = out.ok_or_else(|| CliError::Usage("pack requires --out <path.k3obj>".into()))?;
    let summary: PackSummary = pack_gguf_to_k3obj(&gguf_path, &out_path, trace.as_deref())?;

    if json {
        return Ok(serde_json::to_string_pretty(&summary)?);
    }
    Ok(format!(
        "packed {} ({}, {} layers x {} experts, {:.2} GiB total, ~{:.2} MiB/tok top-8, manifest {})",
        summary.out_path,
        summary.arch_id,
        summary.n_layers,
        summary.n_expert,
        summary.total_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        summary.bytes_per_token_top8 as f64 / (1024.0 * 1024.0),
        &summary.manifest_hash[..16],
    ))
}

fn cmd_probe(args: &[&str]) -> Result<String, CliError> {
    let mut cache_dir: Option<PathBuf> = None;
    let mut cfg = ProbeConfig::default();
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--cache-dir" => {
                cache_dir = Some(PathBuf::from(next_val(args, &mut i, "--cache-dir")?))
            }
            "--force" => cfg.force = true,
            "--device-bus-gb-s" => {
                let raw = next_val(args, &mut i, "--device-bus-gb-s")?;
                cfg.device_bus_gb_s_override = Some(parse_f64(raw, "--device-bus-gb-s")?);
            }
            "--json" => json = true,
            flag => return Err(CliError::Usage(format!("unknown flag '{flag}' for probe"))),
        }
        i += 1;
    }

    let dir =
        cache_dir.ok_or_else(|| CliError::Usage("probe requires --cache-dir <dir>".into()))?;
    let snap: ProbeSnapshot = probe_or_load(&dir, &cfg)?;
    if json {
        return Ok(serde_json::to_string_pretty(&snap)?);
    }
    Ok(format!(
        "probe {} ({}, {} CPUs, {} GiB RAM): seq={:.2} GB/s gather={:.2} GB/s nvme={:.2} GB/s iq3={:.2}/{:.2} GB/s iq4={:.2}/{:.2} GB/s ({} ms)",
        if snap.cache_hit {
            "cache-hit"
        } else {
            "measured"
        },
        &snap.fingerprint_hex[..16.min(snap.fingerprint_hex.len())],
        snap.logical_cpus,
        snap.mem_total_gib,
        snap.rates.host_seq_gb_s,
        snap.rates.host_gather_gb_s,
        snap.rates.nvme_rand_gb_s,
        snap.rates.iq3_single_gb_s,
        snap.rates.iq3_all_gb_s,
        snap.rates.iq4_single_gb_s,
        snap.rates.iq4_all_gb_s,
        snap.probe_ms,
    ))
}

fn cmd_link(args: &[&str], mut probe_cfg: ProbeConfig) -> Result<String, CliError> {
    let mut obj_path: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut device_mib = 0u64;
    let mut host_mib = 0u64;
    let mut workers: Vec<WorkerSpec> = Vec::new();
    let mut trace_path: Option<PathBuf> = None;
    let mut kernel_layout = KernelLayout::Canonical;
    let mut allow_widen = false;
    let mut nvme_direct_io = false;
    let mut emit_f53q = false;
    let mut emit_worker_bins = false;
    let mut mirror_workers = false;
    let mut host_spill_mib = 0u64;
    let mut symlink: Option<PathBuf> = None;
    let mut offline = false;
    let mut force = false;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--obj" => obj_path = Some(PathBuf::from(next_val(args, &mut i, "--obj")?)),
            "--cache-dir" => {
                cache_dir = Some(PathBuf::from(next_val(args, &mut i, "--cache-dir")?))
            }
            "--device-mib" => {
                device_mib = parse_u64(next_val(args, &mut i, "--device-mib")?, "--device-mib")?
            }
            "--host-mib" => {
                host_mib = parse_u64(next_val(args, &mut i, "--host-mib")?, "--host-mib")?
            }
            "--worker" => workers.push(parse_worker_flag(next_val(args, &mut i, "--worker")?)?),
            "--trace" => trace_path = Some(PathBuf::from(next_val(args, &mut i, "--trace")?)),
            "--kernel-layout" => {
                kernel_layout = match next_val(args, &mut i, "--kernel-layout")? {
                    "canonical" => KernelLayout::Canonical,
                    "ymm256" => KernelLayout::Ymm256,
                    "warp32" => KernelLayout::Warp32,
                    bad => {
                        return Err(CliError::Usage(format!(
                            "invalid --kernel-layout '{bad}' (expected canonical|ymm256|warp32)"
                        )));
                    }
                };
            }
            "--allow-widen" => allow_widen = true,
            "--nvme-direct-io" => nvme_direct_io = true,
            "--emit-f53q" => emit_f53q = true,
            "--emit-worker-bins" => emit_worker_bins = true,
            "--mirror-workers" => mirror_workers = true,
            "--host-spill-mib" => {
                host_spill_mib = parse_u64(
                    next_val(args, &mut i, "--host-spill-mib")?,
                    "--host-spill-mib",
                )?
            }
            "--symlink" => symlink = Some(PathBuf::from(next_val(args, &mut i, "--symlink")?)),
            "--device-bus-gb-s" => {
                let raw = next_val(args, &mut i, "--device-bus-gb-s")?;
                probe_cfg.device_bus_gb_s_override = Some(parse_f64(raw, "--device-bus-gb-s")?);
            }
            "--offline" => offline = true,
            "--force" => {
                force = true;
                probe_cfg.force = true;
            }
            "--json" => json = true,
            flag => return Err(CliError::Usage(format!("unknown flag '{flag}' for link"))),
        }
        i += 1;
    }

    let obj =
        obj_path.ok_or_else(|| CliError::Usage("link requires --obj <store.k3obj>".into()))?;
    let cache =
        cache_dir.ok_or_else(|| CliError::Usage("link requires --cache-dir <dir>".into()))?;
    let host_spill_bytes = host_spill_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| CliError::Usage("--host-spill-mib overflows u64 bytes".into()))?;
    if (mirror_workers || host_spill_bytes > 0)
        && (!emit_f53q || !emit_worker_bins || workers.is_empty())
    {
        return Err(CliError::Usage(
            "--mirror-workers and --host-spill-mib require --emit-f53q, --emit-worker-bins, and at least one --worker"
                .into(),
        ));
    }

    let snap = probe_or_load(&cache, &probe_cfg)?;
    let rates = HardwareRates::from(&snap.rates);
    let worker_rtts = if offline || workers.is_empty() {
        Vec::new()
    } else {
        probe_worker_rtts(&workers, Duration::from_millis(250))
    };

    let device_bytes = device_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| CliError::Usage("--device-mib overflows u64 bytes".into()))?;
    let host_bytes = host_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| CliError::Usage("--host-mib overflows u64 bytes".into()))?;

    let outcome = link_k3obj_to_k3lnk(
        &obj,
        &LinkRequest {
            cache_dir: &cache,
            kernel_layout,
            budgets: TierBudgets {
                device_bytes,
                host_bytes,
            },
            workers: &workers,
            rates: &rates,
            trace_path: trace_path.as_deref(),
            allow_widen,
            nvme_direct_io,
            emit_f53q,
            emit_worker_bins,
            mirror: WorkerMirrorConfig {
                mirror_workers,
                host_spill_bytes,
            },
            symlink: symlink.as_deref(),
            force,
        },
    )?;

    if json {
        return Ok(serde_json::to_string_pretty(&LinkJsonOutput {
            outcome: &outcome,
            worker_rtts,
        })?);
    }
    let s: &LinkSummary = outcome.summary();
    let mirrored: u32 = s.worker_bundles.iter().map(|b| b.mirrored_records).sum();
    let spilled: u32 = s.worker_bundles.iter().map(|b| b.host_spill_records).sum();
    let mirror_note = if mirrored > 0 || spilled > 0 {
        format!(", mirrored={mirrored}, spilled={spilled}")
    } else {
        String::new()
    };
    Ok(format!(
        "{} {} (key={}, layout={}, dev={}, host={} [widened {}], remote={}, nvme={}{}, verified {} experts in {} us)",
        if s.cache_hit { "cache-hit" } else { "linked" },
        s.k3lnk_path,
        &s.link_key[..16],
        s.kernel_layout,
        s.device_records,
        s.host_records,
        s.host_widened_records + s.device_widened_records,
        s.remote_records,
        s.nvme_records,
        mirror_note,
        s.verify_experts_checked,
        s.verify_elapsed_us,
    ))
}

fn cmd_verify(args: &[&str]) -> Result<String, CliError> {
    let mut target: Option<PathBuf> = None;
    let mut full_sweep = false;
    let mut json = false;

    for &arg in args {
        match arg {
            "--verify-store" => full_sweep = true,
            "--json" => json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown flag '{flag}' for verify")));
            }
            path_str => {
                if target.is_some() {
                    return Err(CliError::Usage(
                        "verify takes one <store.k3lnk> path".into(),
                    ));
                }
                target = Some(PathBuf::from(path_str));
            }
        }
    }

    let path = target.ok_or_else(|| CliError::Usage("verify requires <store.k3lnk>".into()))?;
    let report: VerifyReport = verify_k3lnk(&path, full_sweep)?;
    if json {
        return Ok(serde_json::to_string_pretty(&report)?);
    }
    Ok(format!(
        "verified {} ({}, {} experts checked in {} us, key={})",
        report.path,
        if report.full_sweep {
            "full-sweep"
        } else {
            "spot-check"
        },
        report.experts_checked,
        report.elapsed_us,
        &report.link_key[..16],
    ))
}

fn cmd_inspect(args: &[&str]) -> Result<String, CliError> {
    let mut target: Option<PathBuf> = None;
    let mut json = false;

    for &arg in args {
        match arg {
            "--json" => json = true,
            flag if flag.starts_with('-') => {
                return Err(CliError::Usage(format!(
                    "unknown flag '{flag}' for inspect"
                )));
            }
            path_str => {
                if target.is_some() {
                    return Err(CliError::Usage("inspect takes one store path".into()));
                }
                target = Some(PathBuf::from(path_str));
            }
        }
    }

    let path = target
        .ok_or_else(|| CliError::Usage("inspect requires <store.k3obj|store.k3lnk>".into()))?;
    let mut magic = [0u8; 8];
    File::open(&path)?.read_exact(&mut magic)?;

    if &magic == K3OBJ_MAGIC {
        let obj = K3ObjFile::open(&path)?;
        let info = obj.inspect(&path);
        if json {
            return Ok(serde_json::to_string_pretty(&info)?);
        }
        Ok(format!(
            "k3obj {} (arch={}, {} layers x {} experts, spine={} B, manifest={})",
            info.path,
            info.arch_id,
            info.n_layers,
            info.n_expert,
            info.spine_bytes,
            &info.manifest_hash[..16],
        ))
    } else if &magic == K3LNK_MAGIC {
        let lnk = K3LnkFile::open(&path)?;
        let info = lnk.inspect(&path);
        if json {
            return Ok(serde_json::to_string_pretty(&info)?);
        }
        Ok(format!(
            "k3lnk {} (arch={}, layout={}, dev={}, host={}, remote={}, nvme={}, key={})",
            info.path,
            info.arch_id,
            info.kernel_layout,
            info.tier_counts.device_bank,
            info.tier_counts.host_bank,
            info.tier_counts.remote_worker,
            info.tier_counts.local_nvme,
            &info.link_key[..16],
        ))
    } else {
        Err(CliError::Usage(format!(
            "{}: unrecognized magic (expected .k3obj or .k3lnk)",
            path.display()
        )))
    }
}

fn next_val<'a>(args: &[&'a str], idx: &mut usize, flag: &str) -> Result<&'a str, CliError> {
    let next = *idx + 1;
    let Some(&val) = args.get(next) else {
        return Err(CliError::Usage(format!("missing value after {flag}")));
    };
    *idx = next;
    Ok(val)
}

fn parse_u64(raw: &str, flag: &str) -> Result<u64, CliError> {
    raw.parse::<u64>()
        .map_err(|_| CliError::Usage(format!("invalid integer '{raw}' for {flag}")))
}

fn parse_f64(raw: &str, flag: &str) -> Result<f64, CliError> {
    raw.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| CliError::Usage(format!("invalid rate '{raw}' for {flag}")))
}

/// Parses `<name=host:port:ram_mib[:us_per_pair]>`, supporting IPv4, hostnames, and `[ipv6]:port`.
pub fn parse_worker_flag(spec: &str) -> Result<WorkerSpec, CliError> {
    let Some((name, rest)) = spec.split_once('=') else {
        return Err(CliError::Usage(format!(
            "worker '{spec}' must follow <name=host:port:ram_mib[:us_per_pair]>"
        )));
    };
    let host_end = if let Some(after_bracket) = rest.strip_prefix('[') {
        let Some(close_idx) = after_bracket.find(']') else {
            return Err(CliError::Usage(format!("unclosed '[' in worker '{spec}'")));
        };
        let colon_pos = 1 + close_idx + 1;
        if rest.as_bytes().get(colon_pos) != Some(&b':') {
            return Err(CliError::Usage(format!(
                "missing ':port' after bracketed host in '{spec}'"
            )));
        }
        colon_pos
    } else {
        let Some(colon_pos) = rest.find(':') else {
            return Err(CliError::Usage(format!(
                "missing ':port' in worker '{spec}'"
            )));
        };
        colon_pos
    };

    let after_host = &rest[host_end + 1..];
    let parts: Vec<&str> = after_host.split(':').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return Err(CliError::Usage(format!(
            "worker '{spec}' must end with :port:ram_mib[:us_per_pair]"
        )));
    }
    let port: u16 = parts[0]
        .parse()
        .map_err(|_| CliError::Usage(format!("invalid worker port '{}' in '{spec}'", parts[0])))?;
    if port == 0 {
        return Err(CliError::Usage(format!(
            "worker port must be > 0 in '{spec}'"
        )));
    }
    let ram_mib: u64 = parts[1]
        .parse()
        .map_err(|_| CliError::Usage(format!("invalid ram_mib '{}' in '{spec}'", parts[1])))?;
    let ram_bytes = ram_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| CliError::Usage("worker ram_mib overflows u64".into()))?;
    let us_per_pair = if parts.len() == 3 {
        let parsed: f64 = parts[2].parse().map_err(|_| {
            CliError::Usage(format!("invalid us_per_pair '{}' in '{spec}'", parts[2]))
        })?;
        if !parsed.is_finite() || parsed <= 0.0 {
            return Err(CliError::Usage(format!(
                "us_per_pair must be > 0 in '{spec}'"
            )));
        }
        parsed
    } else {
        500.0
    };
    let us_x100 = (us_per_pair * 100.0).round().max(1.0) as u64;
    let endpoint = format!("{}:{}", &rest[..host_end], port);
    Ok(WorkerSpec::new(name, endpoint, ram_bytes, us_x100)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;
    use wl_core::{QuantType, checked_align_up};

    fn write_test_gguf(
        path: &Path,
        cols: u32,
        rows: u32,
        nx: u32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3_u32.to_le_bytes());
        hdr.extend_from_slice(&3_u64.to_le_bytes());
        hdr.extend_from_slice(&1_u64.to_le_bytes());

        let k = "general.alignment";
        hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
        hdr.extend_from_slice(k.as_bytes());
        hdr.extend_from_slice(&4_u32.to_le_bytes());
        hdr.extend_from_slice(&64_u32.to_le_bytes());

        let up_bytes =
            (QuantType::Iq3Kt.row_bytes(cols)? * u64::from(rows) * u64::from(nx)) as usize;
        let down_bytes =
            (QuantType::Iq4Kt.row_bytes(rows)? * u64::from(cols) * u64::from(nx)) as usize;

        let entries = [
            (
                "blk.5.ffn_gate_exps.weight",
                QuantType::Iq3Kt,
                cols,
                rows,
                up_bytes,
            ),
            (
                "blk.5.ffn_up_exps.weight",
                QuantType::Iq3Kt,
                cols,
                rows,
                up_bytes,
            ),
            (
                "blk.5.ffn_down_exps.weight",
                QuantType::Iq4Kt,
                rows,
                cols,
                down_bytes,
            ),
        ];

        let mut rel = 0u64;
        for (name, q, d0, d1, sz) in entries {
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&3_u32.to_le_bytes());
            hdr.extend_from_slice(&u64::from(d0).to_le_bytes());
            hdr.extend_from_slice(&u64::from(d1).to_le_bytes());
            hdr.extend_from_slice(&u64::from(nx).to_le_bytes());
            hdr.extend_from_slice(&q.as_u32().to_le_bytes());
            hdr.extend_from_slice(&rel.to_le_bytes());
            rel = checked_align_up(rel + sz as u64, 64)?;
        }

        let data_start = checked_align_up(hdr.len() as u64, 64)? as usize;
        let mut full = vec![0x15_u8; data_start + rel as usize];
        full[..hdr.len()].copy_from_slice(&hdr);
        fs::write(path, full)?;
        Ok(())
    }

    fn write_min_gguf(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
        write_test_gguf(path, 256, 256, 2)
    }

    #[test]
    fn worker_flag_parses_ipv4_ipv6_and_optional_latency() -> Result<(), Box<dyn std::error::Error>>
    {
        let w1 = parse_worker_flag("w0=127.0.0.1:9100:4096:325.5")?;
        assert_eq!(w1.name(), "w0");
        assert_eq!(w1.endpoint(), "127.0.0.1:9100");
        assert_eq!(w1.ram_bytes(), 4096 * 1024 * 1024);
        assert_eq!(w1.us_per_pair_x100(), 32_550);

        let w2 = parse_worker_flag("w1=[::1]:9200:512")?;
        assert_eq!(w2.endpoint(), "[::1]:9200");
        assert_eq!(w2.us_per_pair_x100(), 50_000);
        Ok(())
    }

    #[test]
    fn cli_end_to_end_pack_link_verify_inspect_json() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("mini.gguf");
        let k3obj = dir.path().join("mini.k3obj");
        let cache = dir.path().join("cache");
        let sym = dir.path().join("active.k3lnk");
        write_min_gguf(&gguf)?;

        let g_str = gguf.display().to_string();
        let o_str = k3obj.display().to_string();
        let c_str = cache.display().to_string();
        let s_str = sym.display().to_string();

        let pack_out = run_args(&["pack", "--gguf", &g_str, "--out", &o_str, "--json"])?;
        assert!(pack_out.contains("\"n_layers\": 1"));

        let inspect_obj = run_args(&["inspect", &o_str, "--json"])?;
        assert!(inspect_obj.contains("\"kind\": \"k3obj\""));

        let fast_probe = ProbeConfig {
            ram_buf_bytes: 64 * 1024,
            nvme_probe_bytes: 32 * 1024,
            decode_rows: 2,
            device_bus_gb_s_override: None,
            force: false,
        };
        let link_out = run_args_with_probe_cfg(
            &[
                "link",
                "--obj",
                &o_str,
                "--cache-dir",
                &c_str,
                "--host-mib",
                "1",
                "--worker",
                "wa=127.0.0.1:9300:1:450",
                "--kernel-layout",
                "ymm256",
                "--emit-f53q",
                "--symlink",
                &s_str,
                "--offline",
                "--json",
            ],
            fast_probe,
        )?;
        assert!(link_out.contains("\"Linked\""));
        assert!(sym.is_file());

        let verify_spot_out = run_args(&["verify", &s_str, "--json"])?;
        assert!(verify_spot_out.contains("\"full_sweep\": false"));

        let verify_full_out = run_args(&["verify", &s_str, "--verify-store", "--json"])?;
        assert!(verify_full_out.contains("\"full_sweep\": true"));

        let inspect_lnk = run_args(&["inspect", &s_str, "--json"])?;
        assert!(inspect_lnk.contains("\"kind\": \"k3lnk\""));
        Ok(())
    }

    #[test]
    fn mirror_flags_require_emit_f53q_worker_bins_and_workers()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let obj = dir.path().join("m.k3obj").display().to_string();
        let cache = dir.path().join("cache").display().to_string();

        for extra in [
            &["--mirror-workers"][..],
            &["--host-spill-mib", "1"][..],
            &["--emit-f53q", "--mirror-workers"][..],
            &["--emit-f53q", "--emit-worker-bins", "--mirror-workers"][..],
            &[
                "--emit-f53q",
                "--worker",
                "wa=127.0.0.1:9300:1",
                "--mirror-workers",
            ][..],
            &[
                "--emit-f53q",
                "--worker",
                "wa=127.0.0.1:9300:1",
                "--host-spill-mib",
                "1",
            ][..],
        ] {
            let mut argv = vec!["link", "--obj", &obj, "--cache-dir", &cache];
            argv.extend_from_slice(extra);
            let res = run_args(&argv);
            assert!(
                matches!(res, Err(CliError::Usage(_))),
                "expected usage error, got: {res:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn cli_mirror_workers_and_host_spill_emit_overlapping_bundles()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let gguf = dir.path().join("mirror.gguf");
        let k3obj = dir.path().join("mirror.k3obj");
        let cache = dir.path().join("cache");
        write_test_gguf(&gguf, 512, 256, 12)?;

        let g_str = gguf.display().to_string();
        let o_str = k3obj.display().to_string();
        let c_str = cache.display().to_string();
        run_args(&["pack", "--gguf", &g_str, "--out", &o_str, "--json"])?;

        let fast_probe = ProbeConfig {
            ram_buf_bytes: 64 * 1024,
            nvme_probe_bytes: 32 * 1024,
            decode_rows: 2,
            device_bus_gb_s_override: None,
            force: false,
        };
        let text_out = run_args_with_probe_cfg(
            &[
                "link",
                "--obj",
                &o_str,
                "--cache-dir",
                &c_str,
                "--host-mib",
                "1",
                "--worker",
                "wa=127.0.0.1:9310:3:450",
                "--worker",
                "wb=127.0.0.1:9311:3:450",
                "--kernel-layout",
                "canonical",
                "--emit-f53q",
                "--emit-worker-bins",
                "--mirror-workers",
                "--host-spill-mib",
                "1",
                "--offline",
            ],
            fast_probe.clone(),
        )?;
        assert!(
            text_out.contains("mirrored="),
            "missing mirrored in {text_out}"
        );

        let json_out = run_args_with_probe_cfg(
            &[
                "link",
                "--obj",
                &o_str,
                "--cache-dir",
                &c_str,
                "--host-mib",
                "1",
                "--worker",
                "wa=127.0.0.1:9310:3:450",
                "--worker",
                "wb=127.0.0.1:9311:3:450",
                "--kernel-layout",
                "canonical",
                "--emit-f53q",
                "--emit-worker-bins",
                "--mirror-workers",
                "--host-spill-mib",
                "1",
                "--offline",
                "--json",
            ],
            fast_probe,
        )?;
        let parsed: serde_json::Value = serde_json::from_str(&json_out)?;
        let bundles = parsed["outcome"]["CacheHit"]["worker_bundles"]
            .as_array()
            .ok_or("expected CacheHit.worker_bundles array")?;
        assert_eq!(bundles.len(), 2);
        for b in bundles {
            assert!(b["mirrored_records"].as_u64().unwrap_or(0) > 0);
        }
        let wa_set = fs::read_to_string(bundles[0]["set_path"].as_str().ok_or("set_path")?)?;
        let wb_set = fs::read_to_string(bundles[1]["set_path"].as_str().ok_or("set_path")?)?;
        let wa_lines: std::collections::BTreeSet<&str> = wa_set.lines().collect();
        let wb_lines: std::collections::BTreeSet<&str> = wb_set.lines().collect();
        assert!(wa_lines.intersection(&wb_lines).count() > 0);
        Ok(())
    }
}
