use crate::quant::LayoutTag;

/// One expert record considered for widening inside a target tier, ordered hottest first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WidenCandidate {
    pub trace_weight: f64,
    pub canonical_bytes: u64,
    pub widened_bytes: u64,
    pub coder_decode_gb_s: f64,
}

/// Result of evaluating the two-gate widen heuristic on a local tier.
#[derive(Debug, Clone, PartialEq)]
pub struct WidenDecision {
    pub widen_mask: Vec<bool>,
    pub widen_count: usize,
    pub projected_speedup: f64,
    pub alu_bound_candidates: usize,
}

/// Evaluates in O(N) whether pre-decoding the hottest ALU-bound trellis records into
/// `WidenedInt8` improves net token/s under both `WEIGHT_COMPILER.md` Section 3.4 gates:
///
/// 1. `coder_decode_GB_s < 0.85 * tier_bus_GB_s` (the tier is decode-ALU-bound, not bus-bound),
/// 2. Extra bytes per widened record still yield `>= 3 %` projected net token/s gain after
///    accounting for tail records displaced from `tier_budget` to `spill_gb_s`.
pub fn evaluate_widen_tier(
    candidates: &[WidenCandidate],
    tier_budget: u64,
    tier_bus_gb_s: f64,
    spill_gb_s: f64,
    outside_tier_time: f64,
) -> WidenDecision {
    let n = candidates.len();
    if n == 0 || !tier_bus_gb_s.is_finite() || tier_bus_gb_s <= 0.0 || tier_budget == 0 {
        return WidenDecision {
            widen_mask: vec![false; n],
            widen_count: 0,
            projected_speedup: 1.0,
            alu_bound_candidates: 0,
        };
    }

    let safe_spill = if spill_gb_s.is_finite() && spill_gb_s > 0.0 {
        spill_gb_s
    } else {
        0.1
    };
    let safe_outside = if outside_tier_time.is_finite() && outside_tier_time > 0.0 {
        outside_tier_time
    } else {
        0.0
    };

    let mut base_time = 0.0_f64;
    let mut total_canon = 0u64;
    let mut alu_bound_candidates = 0usize;
    let mut alu_bound = vec![false; n];
    let mut canon_times = Vec::with_capacity(n);
    let mut spill_penalties = Vec::with_capacity(n);

    for (i, cand) in candidates.iter().enumerate() {
        let decode_rate = sanitize_rate(cand.coder_decode_gb_s, tier_bus_gb_s);
        let eff_rate = decode_rate.min(tier_bus_gb_s);
        let weight = sanitize_weight(cand.trace_weight);
        let ctime = weight * (cand.canonical_bytes as f64) / eff_rate;
        let spill_eff = safe_spill.min(decode_rate);
        let stime = weight * (cand.canonical_bytes as f64) / spill_eff;

        base_time += ctime;
        total_canon = total_canon.saturating_add(cand.canonical_bytes);
        canon_times.push(ctime);
        spill_penalties.push((stime - ctime).max(0.0));

        if cand.widened_bytes > cand.canonical_bytes && decode_rate < 0.85 * tier_bus_gb_s {
            alu_bound[i] = true;
            alu_bound_candidates += 1;
        }
    }

    if base_time <= 0.0 || alu_bound_candidates == 0 || total_canon > tier_budget {
        return WidenDecision {
            widen_mask: vec![false; n],
            widen_count: 0,
            projected_speedup: 1.0,
            alu_bound_candidates,
        };
    }

    let mut headroom = tier_budget - total_canon;
    let mut limit = n;
    let mut running_time = base_time;
    let mut best_time = base_time;
    let mut chosen_order = Vec::new();
    let mut best_chosen_len = 0usize;

    for (idx, hot) in candidates.iter().enumerate() {
        if idx >= limit {
            break;
        }
        if !alu_bound[idx] {
            continue;
        }
        let delta_bytes = hot.widened_bytes - hot.canonical_bytes;
        let widen_time =
            sanitize_weight(hot.trace_weight) * (hot.widened_bytes as f64) / tier_bus_gb_s;
        let time_delta = widen_time - canon_times[idx];
        if time_delta >= 0.0 {
            continue;
        }

        // Simulate spilling the cold tail greedily if extra_bytes exceeds remaining headroom.
        let mut trial_headroom = headroom;
        let mut trial_limit = limit;
        let mut spill_cost = 0.0_f64;
        while trial_headroom < delta_bytes && trial_limit > idx + 1 {
            trial_limit -= 1;
            trial_headroom = trial_headroom.saturating_add(candidates[trial_limit].canonical_bytes);
            spill_cost += spill_penalties[trial_limit];
        }
        if trial_headroom < delta_bytes {
            break;
        }

        let step_delta = time_delta + spill_cost;
        if step_delta < 0.0 {
            headroom = trial_headroom - delta_bytes;
            limit = trial_limit;
            running_time += step_delta;
            chosen_order.push(idx);
            if running_time < best_time {
                best_time = running_time;
                best_chosen_len = chosen_order.len();
            }
        }
    }

    let denom = best_time + safe_outside;
    let speedup = if denom > 0.0 {
        (base_time + safe_outside) / denom
    } else {
        1.0
    };
    if speedup < 1.03 || best_chosen_len == 0 {
        return WidenDecision {
            widen_mask: vec![false; n],
            widen_count: 0,
            projected_speedup: 1.0,
            alu_bound_candidates,
        };
    }

    let mut mask = vec![false; n];
    for &idx in &chosen_order[..best_chosen_len] {
        mask[idx] = true;
    }
    WidenDecision {
        widen_mask: mask,
        widen_count: best_chosen_len,
        projected_speedup: speedup,
        alu_bound_candidates,
    }
}

/// Returns the target `LayoutTag` for an item placed in a local RAM/device tier given widen decision.
pub fn local_layout_for_rank(
    tier_rank: usize,
    widen_mask: &[bool],
    base_layout: LayoutTag,
    can_widen: bool,
) -> LayoutTag {
    if can_widen && widen_mask.get(tier_rank).copied().unwrap_or(false) {
        LayoutTag::WidenedInt8
    } else {
        base_layout
    }
}

fn sanitize_rate(rate: f64, fallback: f64) -> f64 {
    if rate.is_finite() && rate > 0.0 {
        rate
    } else {
        fallback.max(0.1)
    }
}

fn sanitize_weight(weight: f64) -> f64 {
    if weight.is_finite() && weight > 0.0 {
        weight
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_widen_when_tier_is_bus_bound() {
        let cands = vec![
            WidenCandidate {
                trace_weight: 100.0,
                canonical_bytes: 10_000_000,
                widened_bytes: 27_000_000,
                coder_decode_gb_s: 60.0,
            };
            8
        ];
        // 60.0 is NOT < 0.85 * 64.0 (54.4)
        let decision = evaluate_widen_tier(&cands, 80_000_000, 64.0, 4.0, 0.0);
        assert_eq!(decision.widen_count, 0);
        assert_eq!(decision.alu_bound_candidates, 0);
    }

    #[test]
    fn rejects_widen_when_spill_penalty_erases_gain() {
        // Uniform weights on a tight budget: widening spills slow NVMe reads and loses overall.
        let cands = vec![
            WidenCandidate {
                trace_weight: 10.0,
                canonical_bytes: 10_000_000,
                widened_bytes: 30_000_000,
                coder_decode_gb_s: 12.0,
            };
            4
        ];
        let decision = evaluate_widen_tier(&cands, 40_000_000, 60.0, 1.5, 0.0);
        assert_eq!(decision.widen_count, 0);
        assert_eq!(decision.alu_bound_candidates, 4);
    }

    #[test]
    fn accepts_widen_past_leading_non_trellis_candidate() {
        let mut cands = Vec::with_capacity(16);
        // Leading hot item is non-trellis (`widened == canonical`), followed by hot trellis items.
        cands.push(WidenCandidate {
            trace_weight: 500.0,
            canonical_bytes: 10_000_000,
            widened_bytes: 10_000_000,
            coder_decode_gb_s: 60.0,
        });
        for i in 1..16 {
            cands.push(WidenCandidate {
                trace_weight: if i <= 2 { 500.0 } else { 1.0 },
                canonical_bytes: 10_000_000,
                widened_bytes: 27_000_000,
                coder_decode_gb_s: 9.0,
            });
        }
        let decision = evaluate_widen_tier(&cands, 200_000_000, 60.0, 5.0, 0.0);
        assert!(!decision.widen_mask[0]);
        assert!(decision.widen_mask[1]);
        assert!(decision.widen_mask[2]);
        assert!(decision.widen_count >= 2);
        assert!(decision.projected_speedup >= 1.03);

        // Diluting with massive outside-tier model traffic drops whole-model net gain below 1.03.
        let diluted = evaluate_widen_tier(&cands, 200_000_000, 60.0, 5.0, 1.0e12);
        assert_eq!(diluted.widen_count, 0);
    }
}
