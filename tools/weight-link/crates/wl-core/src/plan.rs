use std::collections::BTreeSet;

use crate::CoreError;
use crate::quant::{KernelLayout, LayerSpec, LayoutTag, TierKind};
use crate::widen::{WidenCandidate, evaluate_widen_tier, local_layout_for_rank};

/// Measured hardware rates (`GB/s`) returned by startup probes.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareRates {
    pub device_bus_gb_s: f64,
    pub host_seq_gb_s: f64,
    pub host_gather_gb_s: f64,
    pub nvme_rand_gb_s: f64,
    pub iq3_single_gb_s: f64,
    pub iq3_all_gb_s: f64,
    pub iq4_single_gb_s: f64,
    pub iq4_all_gb_s: f64,
}

impl HardwareRates {
    pub fn validate(&self) -> Result<(), CoreError> {
        let fields = [
            ("device_bus_gb_s", self.device_bus_gb_s),
            ("host_seq_gb_s", self.host_seq_gb_s),
            ("host_gather_gb_s", self.host_gather_gb_s),
            ("nvme_rand_gb_s", self.nvme_rand_gb_s),
            ("iq3_single_gb_s", self.iq3_single_gb_s),
            ("iq3_all_gb_s", self.iq3_all_gb_s),
            ("iq4_single_gb_s", self.iq4_single_gb_s),
            ("iq4_all_gb_s", self.iq4_all_gb_s),
        ];
        for (field, val) in fields {
            if !val.is_finite() || val < 0.0 {
                return Err(CoreError::InvalidRate { field });
            }
        }
        Ok(())
    }

    pub fn bucketed(&self) -> Result<BucketedRates, CoreError> {
        self.validate()?;
        Ok(BucketedRates {
            device_bus_band: bucket_5pct(self.device_bus_gb_s),
            host_seq_band: bucket_5pct(self.host_seq_gb_s),
            host_gather_band: bucket_5pct(self.host_gather_gb_s),
            nvme_rand_band: bucket_5pct(self.nvme_rand_gb_s),
            iq3_single_band: bucket_5pct(self.iq3_single_gb_s),
            iq3_all_band: bucket_5pct(self.iq3_all_gb_s),
            iq4_single_band: bucket_5pct(self.iq4_single_gb_s),
            iq4_all_band: bucket_5pct(self.iq4_all_gb_s),
        })
    }

    pub fn coder_all_gb_s(&self, layer: &LayerSpec) -> f64 {
        let g = layer.gate_type().map(|t| self.coder_rate_for_type(t));
        let u = self.coder_rate_for_type(layer.up_type());
        let d = self.coder_rate_for_type(layer.down_type());
        let denom = match g {
            Some(gr) => {
                (layer.gate_bytes() as f64 / gr)
                    + (layer.up_bytes() as f64 / u)
                    + (layer.down_bytes() as f64 / d)
            }
            None => (layer.up_bytes() as f64 / u) + (layer.down_bytes() as f64 / d),
        };
        if denom > 0.0 {
            layer.canonical_record_bytes() as f64 / denom
        } else {
            self.iq3_all_gb_s.max(0.1)
        }
    }

    fn coder_rate_for_type(&self, quant: crate::QuantType) -> f64 {
        match quant {
            crate::QuantType::Iq3Kt => self.iq3_all_gb_s.max(0.1),
            crate::QuantType::Iq4Kt => self.iq4_all_gb_s.max(0.1),
            _ => self.host_seq_gb_s.max(self.iq4_all_gb_s).max(0.1),
        }
    }
}

/// Hardware rates bucketed into 5 % logarithmic bands so minor run-to-run jitter never causes relinks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BucketedRates {
    pub device_bus_band: u32,
    pub host_seq_band: u32,
    pub host_gather_band: u32,
    pub nvme_rand_band: u32,
    pub iq3_single_band: u32,
    pub iq3_all_band: u32,
    pub iq4_single_band: u32,
    pub iq4_all_band: u32,
}

/// Maps a rate in `GB/s` into a deterministic 5 % logarithmic band (`0` for non-positive/non-finite).
pub fn bucket_5pct(gb_s: f64) -> u32 {
    if !gb_s.is_finite() || gb_s <= 0.0 {
        return 0;
    }
    let clamped = gb_s.clamp(0.01, 100_000.0);
    let band = ((clamped * 100.0).ln() / 1.05_f64.ln()).round();
    if band <= 0.0 {
        1
    } else {
        (band as u32).saturating_add(1)
    }
}

/// Validates a safe single-component worker identifier (`[A-Za-z0-9._-]`, no path traversal).
pub fn is_valid_worker_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= WorkerSpec::MAX_NAME_LEN
        && !name.starts_with('.')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Validated remote CPU worker target descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerSpec {
    name: String,
    endpoint: String,
    ram_bytes: u64,
    us_per_pair_x100: u64,
}

impl WorkerSpec {
    pub const MAX_NAME_LEN: usize = 32;
    pub const MAX_ENDPOINT_LEN: usize = 64;

    pub fn new(
        name: impl Into<String>,
        endpoint: impl Into<String>,
        ram_bytes: u64,
        us_per_pair_x100: u64,
    ) -> Result<Self, CoreError> {
        let name = name.into();
        let endpoint = endpoint.into();
        if !is_valid_worker_name(&name) {
            return Err(CoreError::InvalidWorkerSpec { field: "name" });
        }
        if endpoint.is_empty()
            || endpoint.len() > Self::MAX_ENDPOINT_LEN
            || !endpoint.is_ascii()
            || endpoint.bytes().any(|b| b.is_ascii_control())
        {
            return Err(CoreError::InvalidWorkerSpec { field: "endpoint" });
        }
        if us_per_pair_x100 == 0 {
            return Err(CoreError::InvalidWorkerSpec {
                field: "us_per_pair_x100",
            });
        }
        Ok(Self {
            name,
            endpoint,
            ram_bytes,
            us_per_pair_x100,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub const fn ram_bytes(&self) -> u64 {
        self.ram_bytes
    }

    pub const fn us_per_pair_x100(&self) -> u64 {
        self.us_per_pair_x100
    }
}

/// Configured RAM budgets for local tiers (`0` disables a tier).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TierBudgets {
    pub device_bytes: u64,
    pub host_bytes: u64,
}

/// Placement policy parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacementConfig<'a> {
    pub kernel_layout: KernelLayout,
    pub budgets: TierBudgets,
    pub workers: &'a [WorkerSpec],
    pub rates: &'a HardwareRates,
    pub allow_widen: bool,
    pub nvme_direct_io: bool,
}

/// One static resident dispatch entry in `.k3lnk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentEntry {
    pub layer_ord: u16,
    pub expert: u16,
    pub tier: TierKind,
    pub worker_index: u16,
    pub layout: LayoutTag,
    pub arena_offset: u64,
    pub record_len: u64,
    pub trace_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TierStats {
    pub device_records: usize,
    pub device_bytes: u64,
    pub host_records: usize,
    pub host_bytes: u64,
    pub host_widened_records: usize,
    pub device_widened_records: usize,
    pub remote_records: usize,
    pub remote_bytes: u64,
    pub nvme_records: usize,
    pub nvme_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerAssignment {
    pub worker_index: usize,
    pub records: usize,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlacementSummary {
    pub layer_id: u32,
    pub tier_counts: [usize; 4],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPlan {
    pub entries: Vec<ResidentEntry>,
    pub ordered_indices: Vec<usize>,
    pub stats: TierStats,
    pub worker_assignments: Vec<WorkerAssignment>,
    pub layer_summaries: Vec<LayerPlacementSummary>,
    pub arena_sizes: [u64; 4],
    pub worker_slab_offsets: Vec<u64>,
    pub worker_slab_bytes: Vec<u64>,
}

const NVME_DIRECT_ALIGN: u64 = 4096;

pub fn checked_align_up(value: u64, align: u64) -> Result<u64, CoreError> {
    if align <= 1 {
        return Ok(value);
    }
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or(CoreError::ArithmeticOverflow("align_up"))
    }
}

/// Plans greedy tier placement and optional widening across `DeviceBank`, `HostBank`,
/// latency-weighted `RemoteWorker`s, and `LocalNvme`.
pub fn plan_placement(
    layers: &[LayerSpec],
    n_expert: u32,
    trace_counts: &[u64],
    cfg: &PlacementConfig<'_>,
) -> Result<PlacementPlan, CoreError> {
    cfg.rates.validate()?;
    if n_expert == 0 {
        return Err(CoreError::InvalidDimension {
            field: "n_expert",
            value: n_expert,
        });
    }
    if layers.len() > usize::from(u16::MAX)
        || n_expert > u32::from(u16::MAX)
        || cfg.workers.len() >= usize::from(u16::MAX)
    {
        return Err(CoreError::ArithmeticOverflow("resident index u16 bound"));
    }

    let mut seen_layers = BTreeSet::new();
    for layer in layers {
        if !seen_layers.insert(layer.layer_id()) {
            return Err(CoreError::DuplicateLayerId(layer.layer_id()));
        }
    }

    let mut seen_workers = BTreeSet::new();
    for w in cfg.workers {
        if !seen_workers.insert(w.name()) {
            return Err(CoreError::InvalidWorkerSpec {
                field: "duplicate name",
            });
        }
    }

    let n_exp_usize = n_expert as usize;
    let total = layers
        .len()
        .checked_mul(n_exp_usize)
        .ok_or(CoreError::ArithmeticOverflow("total expert records"))?;
    if trace_counts.len() != total {
        return Err(CoreError::InvalidTraceLength {
            expected: total,
            actual: trace_counts.len(),
        });
    }

    let mut ranked: Vec<(usize, u32, u32, u64)> = Vec::with_capacity(total);
    for (lo, layer) in layers.iter().enumerate() {
        for exp in 0..n_expert {
            let flat = lo * n_exp_usize + exp as usize;
            ranked.push((flat, layer.layer_id(), exp, trace_counts[flat]));
        }
    }

    ranked.sort_by(|a, b| {
        b.3.cmp(&a.3)
            .then_with(|| {
                let ta = (a.2 + a.1.wrapping_mul(37)) % n_expert;
                let tb = (b.2 + b.1.wrapping_mul(37)) % n_expert;
                ta.cmp(&tb)
            })
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let ordered_indices: Vec<usize> = ranked.iter().map(|r| r.0).collect();

    let base_local_layout = cfg.kernel_layout.as_layout_tag();
    let total_trace_hits: u64 = trace_counts.iter().copied().fold(0u64, u64::saturating_add);
    let cold_trace = total_trace_hits == 0;

    let mut entries = vec![
        ResidentEntry {
            layer_ord: 0,
            expert: 0,
            tier: TierKind::LocalNvme,
            worker_index: u16::MAX,
            layout: LayoutTag::Canonical,
            arena_offset: 0,
            record_len: 0,
            trace_count: 0,
        };
        total
    ];

    let mut cursor = 0usize;
    let mut stats = TierStats::default();
    let mut arena_sizes = [0u64; 4];

    // 1. DeviceBank placement + optional widen
    let dev_take = collect_fitting_prefix(
        &ranked[cursor..],
        layers,
        n_exp_usize,
        cfg.budgets.device_bytes,
    );
    let dev_widen_mask = if cfg.allow_widen && dev_take > 0 && cfg.rates.device_bus_gb_s > 0.0 {
        let total_worker_ram: u64 = cfg
            .workers
            .iter()
            .fold(0u64, |acc, w| acc.saturating_add(w.ram_bytes()));
        let rem_after_dev = sum_canonical_bytes(&ranked[cursor + dev_take..], layers, n_exp_usize);
        let host_absorbs = cfg.budgets.host_bytes > rem_after_dev && cfg.rates.host_seq_gb_s > 0.0;
        let workers_absorb = !host_absorbs
            && cfg.budgets.host_bytes.saturating_add(total_worker_ram) > rem_after_dev;
        let spill_gb = best_spill_rate(host_absorbs, workers_absorb, cfg.rates);
        let outside_time = estimate_outside_time(
            &ranked[cursor + dev_take..],
            layers,
            n_exp_usize,
            cfg.budgets.host_bytes,
            total_worker_ram,
            cfg.rates,
            cold_trace,
        );
        let cands = build_widen_candidates(
            &ranked[cursor..cursor + dev_take],
            layers,
            n_exp_usize,
            cfg.rates,
            cold_trace,
        );
        evaluate_widen_tier(
            &cands,
            cfg.budgets.device_bytes,
            cfg.rates.device_bus_gb_s,
            spill_gb,
            outside_time,
        )
        .widen_mask
    } else {
        Vec::new()
    };
    let mut dev_used = 0u64;
    let mut dev_rank = 0usize;
    while cursor < ranked.len() {
        let (flat, _, exp, tcount) = ranked[cursor];
        let lo = flat / n_exp_usize;
        let layer = &layers[lo];
        let layout = local_layout_for_rank(
            dev_rank,
            &dev_widen_mask,
            base_local_layout,
            layer.can_widen(),
        );
        let rlen = layer.record_bytes_for_layout(layout);
        if dev_used.saturating_add(rlen) > cfg.budgets.device_bytes {
            break;
        }
        entries[flat] = ResidentEntry {
            layer_ord: lo as u16,
            expert: exp as u16,
            tier: TierKind::DeviceBank,
            worker_index: u16::MAX,
            layout,
            arena_offset: dev_used,
            record_len: rlen,
            trace_count: tcount,
        };
        dev_used += rlen;
        stats.device_records += 1;
        if layout == LayoutTag::WidenedInt8 {
            stats.device_widened_records += 1;
        }
        dev_rank += 1;
        cursor += 1;
    }
    stats.device_bytes = dev_used;
    arena_sizes[TierKind::DeviceBank as usize] = dev_used;

    // 2. HostBank placement + optional widen
    let host_start = cursor;
    let host_take = collect_fitting_prefix(
        &ranked[cursor..],
        layers,
        n_exp_usize,
        cfg.budgets.host_bytes,
    );
    let host_widen_mask = if cfg.allow_widen && host_take > 0 && cfg.rates.host_seq_gb_s > 0.0 {
        let total_worker_ram: u64 = cfg
            .workers
            .iter()
            .fold(0u64, |acc, w| acc.saturating_add(w.ram_bytes()));
        let rem_after_host =
            sum_canonical_bytes(&ranked[cursor + host_take..], layers, n_exp_usize);
        let workers_absorb = total_worker_ram > rem_after_host && !cfg.workers.is_empty();
        let spill_gb = best_spill_rate(false, workers_absorb, cfg.rates);
        let outside_time = estimate_outside_time(
            &ranked[cursor + host_take..],
            layers,
            n_exp_usize,
            0,
            total_worker_ram,
            cfg.rates,
            cold_trace,
        ) + sum_device_time(
            &ranked[..host_start],
            &entries,
            layers,
            n_exp_usize,
            cfg.rates,
            cold_trace,
        );
        let cands = build_widen_candidates(
            &ranked[cursor..cursor + host_take],
            layers,
            n_exp_usize,
            cfg.rates,
            cold_trace,
        );
        evaluate_widen_tier(
            &cands,
            cfg.budgets.host_bytes,
            cfg.rates.host_seq_gb_s,
            spill_gb,
            outside_time,
        )
        .widen_mask
    } else {
        Vec::new()
    };
    let mut host_used = 0u64;
    let mut host_rank = 0usize;
    while cursor < ranked.len() {
        let (flat, _, exp, tcount) = ranked[cursor];
        let lo = flat / n_exp_usize;
        let layer = &layers[lo];
        let layout = local_layout_for_rank(
            host_rank,
            &host_widen_mask,
            base_local_layout,
            layer.can_widen(),
        );
        let rlen = layer.record_bytes_for_layout(layout);
        if host_used.saturating_add(rlen) > cfg.budgets.host_bytes {
            break;
        }
        entries[flat] = ResidentEntry {
            layer_ord: lo as u16,
            expert: exp as u16,
            tier: TierKind::HostBank,
            worker_index: u16::MAX,
            layout,
            arena_offset: host_used,
            record_len: rlen,
            trace_count: tcount,
        };
        host_used += rlen;
        stats.host_records += 1;
        if layout == LayoutTag::WidenedInt8 {
            stats.host_widened_records += 1;
        }
        host_rank += 1;
        cursor += 1;
    }
    stats.host_bytes = host_used;
    arena_sizes[TierKind::HostBank as usize] = host_used;

    // 3. RemoteWorker partitioning proportional to 1 / us_per_pair using smooth weighted deficit scheduling.
    let nw = cfg.workers.len();
    let mut worker_rem: Vec<u64> = cfg.workers.iter().map(WorkerSpec::ram_bytes).collect();
    let worker_weights: Vec<f64> = cfg
        .workers
        .iter()
        .map(|w| 100.0 / (w.us_per_pair_x100() as f64))
        .collect();
    let mut worker_credits = vec![0.0_f64; nw];
    let mut worker_lists: Vec<Vec<(usize, u32, u64, u64)>> = vec![Vec::new(); nw];

    while cursor < ranked.len() && nw > 0 {
        let (flat, _, exp, tcount) = ranked[cursor];
        let lo = flat / n_exp_usize;
        let rlen = layers[lo].canonical_record_bytes();

        let mut active_weight_sum = 0.0_f64;
        for wi in 0..nw {
            if worker_rem[wi] >= rlen {
                active_weight_sum += worker_weights[wi];
            }
        }
        if active_weight_sum <= 0.0 {
            break;
        }

        let mut best_wi = None;
        let mut best_credit = f64::NEG_INFINITY;
        for wi in 0..nw {
            if worker_rem[wi] >= rlen {
                worker_credits[wi] += worker_weights[wi];
                if worker_credits[wi] > best_credit {
                    best_credit = worker_credits[wi];
                    best_wi = Some(wi);
                }
            }
        }

        let Some(chosen) = best_wi else {
            break;
        };
        worker_credits[chosen] -= active_weight_sum;
        worker_rem[chosen] -= rlen;
        worker_lists[chosen].push((flat, exp, rlen, tcount));
        cursor += 1;
    }

    // Order each worker's records canonically (ascending layer_ord, expert) and lay out contiguous unpadded slabs.
    let mut worker_assignments = Vec::with_capacity(nw);
    let mut worker_slab_offsets = Vec::with_capacity(nw);
    let mut worker_slab_bytes = Vec::with_capacity(nw);
    let mut remote_arena_off = 0u64;

    for (wi, list) in worker_lists.iter_mut().enumerate() {
        list.sort_by_key(|&(flat, _, _, _)| flat);
        remote_arena_off = checked_align_up(remote_arena_off, NVME_DIRECT_ALIGN)?;
        let slab_start = remote_arena_off;
        let mut slab_off = 0u64;
        for &(flat, exp, rlen, tcount) in list.iter() {
            let lo = flat / n_exp_usize;
            let abs_off = slab_start
                .checked_add(slab_off)
                .ok_or(CoreError::ArithmeticOverflow("remote arena offset"))?;
            entries[flat] = ResidentEntry {
                layer_ord: lo as u16,
                expert: exp as u16,
                tier: TierKind::RemoteWorker,
                worker_index: wi as u16,
                layout: LayoutTag::Canonical,
                arena_offset: abs_off,
                record_len: rlen,
                trace_count: tcount,
            };
            slab_off = slab_off
                .checked_add(rlen)
                .ok_or(CoreError::ArithmeticOverflow("worker slab bytes"))?;
        }
        remote_arena_off = remote_arena_off
            .checked_add(slab_off)
            .ok_or(CoreError::ArithmeticOverflow("remote arena end"))?;
        stats.remote_records += list.len();
        stats.remote_bytes = stats
            .remote_bytes
            .checked_add(slab_off)
            .ok_or(CoreError::ArithmeticOverflow("remote stats bytes"))?;
        worker_slab_offsets.push(slab_start);
        worker_slab_bytes.push(slab_off);
        worker_assignments.push(WorkerAssignment {
            worker_index: wi,
            records: list.len(),
            bytes: slab_off,
        });
    }
    arena_sizes[TierKind::RemoteWorker as usize] = remote_arena_off;

    // 4. LocalNvme cold tail (4 KiB-aligned when direct I/O is enabled, unpadded otherwise).
    let mut nvme_used = 0u64;
    for &(flat, _, exp, tcount) in &ranked[cursor..] {
        let lo = flat / n_exp_usize;
        let rlen = layers[lo].canonical_record_bytes();
        if cfg.nvme_direct_io {
            nvme_used = checked_align_up(nvme_used, NVME_DIRECT_ALIGN)?;
        }
        entries[flat] = ResidentEntry {
            layer_ord: lo as u16,
            expert: exp as u16,
            tier: TierKind::LocalNvme,
            worker_index: u16::MAX,
            layout: LayoutTag::Canonical,
            arena_offset: nvme_used,
            record_len: rlen,
            trace_count: tcount,
        };
        let step = if cfg.nvme_direct_io {
            checked_align_up(rlen, NVME_DIRECT_ALIGN)?
        } else {
            rlen
        };
        nvme_used = nvme_used
            .checked_add(step)
            .ok_or(CoreError::ArithmeticOverflow("nvme arena bytes"))?;
        stats.nvme_records += 1;
        stats.nvme_bytes = stats
            .nvme_bytes
            .checked_add(rlen)
            .ok_or(CoreError::ArithmeticOverflow("nvme stats bytes"))?;
    }
    arena_sizes[TierKind::LocalNvme as usize] = nvme_used;

    let mut layer_summaries: Vec<LayerPlacementSummary> = layers
        .iter()
        .map(|l| LayerPlacementSummary {
            layer_id: l.layer_id(),
            tier_counts: [0; 4],
        })
        .collect();
    for entry in &entries {
        layer_summaries[entry.layer_ord as usize].tier_counts[entry.tier as usize] += 1;
    }

    Ok(PlacementPlan {
        entries,
        ordered_indices,
        stats,
        worker_assignments,
        layer_summaries,
        arena_sizes,
        worker_slab_offsets,
        worker_slab_bytes,
    })
}

fn collect_fitting_prefix(
    ranked: &[(usize, u32, u32, u64)],
    layers: &[LayerSpec],
    n_expert: usize,
    budget: u64,
) -> usize {
    let mut used = 0u64;
    let mut take = 0usize;
    for &(flat, _, _, _) in ranked {
        let rlen = layers[flat / n_expert].canonical_record_bytes();
        if used.saturating_add(rlen) > budget {
            break;
        }
        used += rlen;
        take += 1;
    }
    take
}

fn build_widen_candidates(
    slice: &[(usize, u32, u32, u64)],
    layers: &[LayerSpec],
    n_expert: usize,
    rates: &HardwareRates,
    cold_trace: bool,
) -> Vec<WidenCandidate> {
    slice
        .iter()
        .map(|&(flat, _, _, tcount)| {
            let layer = &layers[flat / n_expert];
            WidenCandidate {
                trace_weight: if cold_trace {
                    1.0
                } else {
                    (tcount as f64).max(0.5)
                },
                canonical_bytes: layer.canonical_record_bytes(),
                widened_bytes: layer.widened_record_bytes(),
                coder_decode_gb_s: rates.coder_all_gb_s(layer),
            }
        })
        .collect()
}

fn sum_canonical_bytes(
    ranked: &[(usize, u32, u32, u64)],
    layers: &[LayerSpec],
    n_expert: usize,
) -> u64 {
    ranked.iter().fold(0u64, |acc, &(flat, _, _, _)| {
        acc.saturating_add(layers[flat / n_expert].canonical_record_bytes())
    })
}

fn sum_device_time(
    dev_ranked: &[(usize, u32, u32, u64)],
    entries: &[ResidentEntry],
    layers: &[LayerSpec],
    n_expert: usize,
    rates: &HardwareRates,
    cold_trace: bool,
) -> f64 {
    dev_ranked
        .iter()
        .fold(0.0_f64, |acc, &(flat, _, _, tcount)| {
            let e = entries[flat];
            let layer = &layers[flat / n_expert];
            let w = if cold_trace {
                1.0
            } else {
                (tcount as f64).max(0.5)
            };
            let rate = if e.layout == LayoutTag::WidenedInt8 {
                rates.device_bus_gb_s.max(0.1)
            } else {
                rates
                    .coder_all_gb_s(layer)
                    .min(rates.device_bus_gb_s.max(0.1))
            };
            acc + w * (e.record_len as f64) / rate
        })
}

fn estimate_outside_time(
    downstream: &[(usize, u32, u32, u64)],
    layers: &[LayerSpec],
    n_expert: usize,
    mut host_rem: u64,
    mut worker_rem: u64,
    rates: &HardwareRates,
    cold_trace: bool,
) -> f64 {
    let mut time = 0.0_f64;
    let worker_rate = rates.nvme_rand_gb_s.max(5.0);
    let nvme_rate = rates.nvme_rand_gb_s.max(0.1);
    for &(flat, _, _, tcount) in downstream {
        let layer = &layers[flat / n_expert];
        let rlen = layer.canonical_record_bytes();
        let w = if cold_trace {
            1.0
        } else {
            (tcount as f64).max(0.5)
        };
        let decode_r = rates.coder_all_gb_s(layer);
        let eff = if host_rem >= rlen && rates.host_seq_gb_s > 0.0 {
            host_rem -= rlen;
            decode_r.min(rates.host_seq_gb_s)
        } else if worker_rem >= rlen {
            worker_rem -= rlen;
            worker_rate
        } else {
            nvme_rate
        };
        time += w * (rlen as f64) / eff.max(0.1);
    }
    time
}

fn best_spill_rate(has_host: bool, has_workers: bool, rates: &HardwareRates) -> f64 {
    if has_host && rates.host_seq_gb_s > 0.0 {
        rates.host_seq_gb_s
    } else if has_workers {
        rates.nvme_rand_gb_s.max(5.0)
    } else {
        rates.nvme_rand_gb_s.max(0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::QuantType;

    fn sample_rates() -> HardwareRates {
        HardwareRates {
            device_bus_gb_s: 120.0,
            host_seq_gb_s: 60.0,
            host_gather_gb_s: 28.0,
            nvme_rand_gb_s: 3.5,
            iq3_single_gb_s: 2.5,
            iq3_all_gb_s: 9.0,
            iq4_single_gb_s: 3.0,
            iq4_all_gb_s: 10.5,
        }
    }

    #[test]
    fn bucket_5pct_ignores_minor_jitter_and_separates_real_steps() {
        let b1 = bucket_5pct(40.0);
        let b2 = bucket_5pct(40.4);
        let b3 = bucket_5pct(48.0);
        assert_eq!(b1, b2);
        assert_ne!(b1, b3);
        assert_eq!(bucket_5pct(0.0), 0);
        assert_eq!(bucket_5pct(-1.0), 0);
    }

    #[test]
    fn remote_workers_partition_proportionally_even_across_mixed_record_sizes()
    -> Result<(), CoreError> {
        let gated = LayerSpec::new(
            3,
            Some(QuantType::Iq3Kt),
            QuantType::Iq3Kt,
            QuantType::Iq4Kt,
            256,
            256,
        )?;
        let gateless = LayerSpec::new(4, None, QuantType::Iq3Kt, QuantType::Iq4Kt, 256, 256)?;
        let big = gated.canonical_record_bytes();
        let small = gateless.canonical_record_bytes();

        // Give fast worker enough room for both gated + gateless, slow worker only enough for small gateless records
        let workers = vec![
            WorkerSpec::new("fast", "127.0.0.1:9001", big * 10 + small * 40, 50_000)?,
            WorkerSpec::new("slow", "127.0.0.1:9002", small * 10, 100_000)?,
        ];
        let rates = sample_rates();
        // Make gated experts hot (first into RemoteWorker) and gateless cold (afterwards)
        let mut trace = vec![0u64; 16];
        for slot in trace.iter_mut().take(8) {
            *slot = 50;
        }
        let cfg = PlacementConfig {
            kernel_layout: KernelLayout::Ymm256,
            budgets: TierBudgets {
                device_bytes: 0,
                host_bytes: 0,
            },
            workers: &workers,
            rates: &rates,
            allow_widen: false,
            nvme_direct_io: true,
        };
        let plan = plan_placement(&[gated, gateless], 8, &trace, &cfg)?;
        // Slow worker couldn't fit `big`, yet STILL receives small gateless records afterwards!
        assert!(plan.worker_assignments[1].records > 0);
        Ok(())
    }

    #[test]
    fn rejects_worker_name_path_traversal_and_duplicates() -> Result<(), CoreError> {
        assert!(WorkerSpec::new("../evil", "127.0.0.1:9000", 1024, 50_000).is_err());
        assert!(WorkerSpec::new("a/b", "127.0.0.1:9000", 1024, 50_000).is_err());
        let layer = LayerSpec::new(3, None, QuantType::Iq3Kt, QuantType::Iq4Kt, 256, 256)?;
        let workers = vec![
            WorkerSpec::new("dup", "127.0.0.1:9001", 1_000_000, 50_000)?,
            WorkerSpec::new("dup", "127.0.0.1:9002", 1_000_000, 50_000)?,
        ];
        let rates = sample_rates();
        let err = plan_placement(
            &[layer],
            2,
            &[0, 0],
            &PlacementConfig {
                kernel_layout: KernelLayout::Canonical,
                budgets: TierBudgets::default(),
                workers: &workers,
                rates: &rates,
                allow_widen: false,
                nvme_direct_io: false,
            },
        );
        assert!(err.is_err());
        Ok(())
    }

    #[test]
    fn cold_trace_tie_breaks_uniformly_and_spills_to_nvme_4k_aligned() -> Result<(), CoreError> {
        let layers = vec![
            LayerSpec::new(
                3,
                Some(QuantType::Iq3Kt),
                QuantType::Iq3Kt,
                QuantType::Iq4Kt,
                256,
                256,
            )?,
            LayerSpec::new(
                4,
                Some(QuantType::Iq3Kt),
                QuantType::Iq3Kt,
                QuantType::Iq4Kt,
                256,
                256,
            )?,
        ];
        let rec = layers[0].canonical_record_bytes();
        let workers = vec![WorkerSpec::new("w0", "127.0.0.1:9000", rec * 2, 50_000)?];
        let rates = sample_rates();
        let trace = vec![0u64; 8];
        let cfg = PlacementConfig {
            kernel_layout: KernelLayout::Canonical,
            budgets: TierBudgets {
                device_bytes: rec * 2,
                host_bytes: rec * 2,
            },
            workers: &workers,
            rates: &rates,
            allow_widen: false,
            nvme_direct_io: true,
        };
        let plan = plan_placement(&layers, 4, &trace, &cfg)?;
        assert_eq!(plan.stats.device_records, 2);
        assert_eq!(plan.stats.host_records, 2);
        assert_eq!(plan.stats.remote_records, 2);
        assert_eq!(plan.stats.nvme_records, 2);
        for entry in plan
            .entries
            .iter()
            .filter(|e| e.tier == TierKind::LocalNvme)
        {
            assert_eq!(entry.arena_offset % 4096, 0);
        }
        Ok(())
    }
}
