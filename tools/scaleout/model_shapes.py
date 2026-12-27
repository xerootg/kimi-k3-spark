#!/usr/bin/env python3
"""Compute all comparison tables and projections for docs/SCALE_OUT_INFERENCE.md.

Reads raw measured evidence from this repository (tokbreak-A2, spine-and-rdbw,
msab, msab2, experiments.md msab3, exacttp/RESULT.md, f53q-q2, tp/rtt) plus
explicitly sourced evo-1 measurements, then computes every table cell and prose
ratio under one fixed set of metric definitions. No number in the design doc is
hand-typed.

Usage:
    python3 tools/scaleout/model_shapes.py
    python3 tools/scaleout/model_shapes.py --json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Raw evidence parsers (single source of truth from repo files)
# ---------------------------------------------------------------------------

def parse_tokbreak_a2(path: pathlib.Path) -> dict[str, float]:
    """Parse docs/evidence/glm-windows-2026-10-30/kw/tokbreak-A2.txt."""
    text = path.read_text(encoding="utf-8")
    out: dict[str, float] = {}
    m_wall = re.search(r"wall median\s+([0-9.]+)\s+us,\s+busy\s+([0-9.]+)\s+us", text)
    if not m_wall:
        raise ValueError(f"Could not parse wall/busy header from {path}")
    out["wall_ms"] = float(m_wall.group(1)) / 1000.0
    out["busy_ms"] = float(m_wall.group(2)) / 1000.0

    key_map = {
        "spine Q5_K": "spine_q5k_ms",
        "spine Q6_K": "spine_q6k_ms",
        "spine Q8_0": "spine_q80_ms",
        "experts IQ2_XS (moe)": "exp_iq2xs_ms",
        "experts IQ3_XXS (moe)": "exp_iq3xxs_ms",
        "experts IQ4_XS (moe)": "exp_iq4xs_ms",
        "output Q4_K": "output_q4k_ms",
        "router F32": "router_f32_ms",
        "quantize": "quantize_ms",
        "small kernels": "small_kernels_ms",
        "memcpy": "memcpy_ms",
    }
    for line in text.splitlines():
        for label, key in key_map.items():
            m = re.match(rf"^\s*{re.escape(label)}\s+([0-9.]+)\s+us/token", line)
            if m:
                out[key] = float(m.group(1)) / 1000.0
    missing = set(key_map.values()) - set(out.keys())
    if missing:
        raise ValueError(f"Missing keys in {path}: {sorted(missing)}")

    out["dense_gemv_ms"] = out["spine_q5k_ms"] + out["spine_q6k_ms"] + out["spine_q80_ms"]
    out["experts_ms"] = out["exp_iq2xs_ms"] + out["exp_iq3xxs_ms"] + out["exp_iq4xs_ms"]
    out["partitionable_ms"] = out["dense_gemv_ms"] + out["experts_ms"]
    out["owner_no_head_ms"] = (
        out["router_f32_ms"] + out["quantize_ms"] + out["small_kernels_ms"] + out["memcpy_ms"]
    )
    out["owner_with_head_ms"] = out["owner_no_head_ms"] + out["output_q4k_ms"]
    out["kernel_sum_ms"] = out["partitionable_ms"] + out["owner_with_head_ms"]
    return out


def parse_spine_inventory(path: pathlib.Path) -> dict[str, float | int]:
    """Parse docs/evidence/glm-windows-2026-10-30/flash-roofline/spine-and-rdbw.txt."""
    text = path.read_text(encoding="utf-8")
    total_mb = 0.0
    tok_embd_mb = 0.0
    output_mb = 0.0
    mtp_mb = 0.0
    trunk_f32_mb = 0.0
    dsa_owner_mb = 0.0
    kda_layers = 0
    dsa_trunk_layers = 0
    dense_ffn_layers = 0
    moe_trunk_layers = 0

    # DSA tensors kept on owner in Shape 1 (wq_a, wkv_a_mqa, and indexer tensors across 11 trunk layers)
    dsa_owner_names = {
        "blk.N.attn_q_a.weight",
        "blk.N.attn_kv_a_mqa.weight",
        "blk.N.indexer.attn_q_b.weight",
        "blk.N.indexer.attn_k.weight",
        "blk.N.indexer_compressor_gate.weight",
        "blk.N.indexer.proj.weight",
        "blk.N.indexer_compressor_ape.weight",
    }

    for line in text.splitlines():
        m = re.match(
            r"^\s*([0-9.]+)\s+MB\s+x\s+(\d+)\s+(\S+)\s+\(([^)]+)\)\s+(\S+)",
            line,
        )
        if not m:
            continue
        mb = float(m.group(1))
        cnt = int(m.group(2))
        qtype = m.group(3)
        name = m.group(5)
        total_mb += mb

        # Identify MTP (layer 45) share of this line
        line_mtp_mb = 0.0
        if "nextn" in name:
            line_mtp_mb = mb
        elif cnt == 1 and name in (
            "blk.N.attn_output.weight",
            "blk.N.attn_q_a.weight",
            "blk.N.ffn_down_shexp.weight",
            "blk.N.ffn_gate_shexp.weight",
            "blk.N.ffn_up_shexp.weight",
        ):
            line_mtp_mb = mb
        elif cnt in (12, 43) and name.startswith("blk.N."):
            line_mtp_mb = mb / cnt
        mtp_mb += line_mtp_mb

        trunk_line_mb = mb - line_mtp_mb
        if name == "token_embd.weight":
            tok_embd_mb += mb
        elif name == "output.weight":
            output_mb += mb
        elif qtype == "F32":
            # F32 router (ffn_gate_inp) + indexer.proj are NOT in spine Q5_K/Q6_K/Q8_0
            trunk_f32_mb += trunk_line_mb

        if name in dsa_owner_names and trunk_line_mb > 0:
            dsa_owner_mb += trunk_line_mb

        if name == "blk.N.attn_k.weight":
            kda_layers = cnt
        elif name == "blk.N.attn_q_a.weight" and qtype == "Q5_K":
            dsa_trunk_layers = cnt
        elif name == "blk.N.ffn_gate.weight":
            dense_ffn_layers = cnt
        elif name == "blk.N.ffn_gate_shexp.weight" and qtype == "Q5_K":
            moe_trunk_layers = cnt

    bw_vals = [float(x) for x in re.findall(r"grid\s+\d+\s+x\s+\d+:\s+([0-9.]+)\s+GB/s", text)]
    active_dense_mb = total_mb - tok_embd_mb - mtp_mb
    # Quantized spine GEMVs only (Q5_K + Q6_K + Q8_0), matching tokbreak-A2 dense_gemv_ms
    partitionable_dense_mb = active_dense_mb - output_mb - trunk_f32_mb
    return {
        "total_spine_mb": total_mb,
        "tok_embd_mb": tok_embd_mb,
        "output_mb": output_mb,
        "mtp_mb": mtp_mb,
        "trunk_f32_mb": trunk_f32_mb,
        "active_dense_mb": active_dense_mb,
        "partitionable_dense_mb": partitionable_dense_mb,
        "dsa_owner_mb": dsa_owner_mb,
        "kda_layers": kda_layers,
        "dsa_trunk_layers": dsa_trunk_layers,
        "trunk_layers": kda_layers + dsa_trunk_layers,
        "dense_ffn_layers": dense_ffn_layers,
        "moe_trunk_layers": moe_trunk_layers,
        "gb10_rdbw_max_gbs": max(bw_vals) if bw_vals else 0.0,
    }


def parse_msab_result(path: pathlib.Path) -> dict[str, dict[str, float]]:
    """Parse SUMMARY JSON lines from msab/msab2 result.txt."""
    out: dict[str, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("SUMMARY "):
            obj = json.loads(line[len("SUMMARY "):])
            out[obj["test"]] = obj
    return out


def parse_msab3_from_ledger(path: pathlib.Path) -> dict[str, dict[str, float]]:
    """Parse the msab3 markdown table from docs/experiments.md."""
    text = path.read_text(encoding="utf-8")
    idx = text.find("window `msab3`")
    if idx < 0:
        raise ValueError("msab3 section not found in docs/experiments.md")
    tail = text[idx:]
    rows: dict[str, dict[str, float]] = {}
    for line in tail.splitlines():
        m = re.match(
            r"^\|\s*(distinct \d|19k context \d)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.-]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.-]+)\s*\|",
            line,
        )
        if m:
            label = m.group(1)
            rows[label] = {
                "P3_ms": float(m.group(2)),
                "P3b_ms": float(m.group(3)) if m.group(3) != "-" else math.nan,
                "M4_ms": float(m.group(4)),
                "M4b_ms": float(m.group(5)) if m.group(5) != "-" else math.nan,
            }
    if len(rows) < 5:
        raise ValueError(f"Expected 5 msab3 rows, parsed {len(rows)}")
    return rows


def parse_exacttp_nuc(path: pathlib.Path) -> dict[str, float]:
    """Parse tools/exacttp/RESULT.md for NUC Q5_K exact GEMV and streaming read."""
    text = path.read_text(encoding="utf-8")
    m8 = re.search(r"\|\s*8\s*\|\s*\*\*([0-9.]+)\*\*.*\|\s*([0-9.]+)\s*\|$", text, re.M)
    m14 = re.search(r"\|\s*14\s*\|\s*([0-9.]+)\s*\|.*\|\s*([0-9.]+)\s*\|$", text, re.M)
    if not (m8 and m14):
        raise ValueError(f"Could not parse 8T/14T rows from {path}")
    return {
        "q5k_8t_gbs": float(m8.group(1)),
        "stream_8t_gbs": float(m8.group(2)),
        "q5k_14t_gbs": float(m14.group(1)),
        "stream_14t_gbs": float(m14.group(2)),
    }


def parse_f53q_q2(path: pathlib.Path) -> dict[str, float]:
    """Parse docs/evidence/glm-windows-2026-10-30/f53q-q2/README.md."""
    text = path.read_text(encoding="utf-8")
    m = re.search(
        r"\|\s*IQ2_XS / IQ3_XXS\s*\|\s*(\d+)\s*us\s*\|\s*(\d+)\s*us\s*\|\s*([0-9,]+)\s*\|",
        text,
    )
    if not m:
        raise ValueError(f"Could not parse IQ2_XS/IQ3_XXS row from {path}")
    return {
        "nuc_pair_k8_us": float(m.group(1)),
        "nuc_pair_k1_us": float(m.group(2)),
        "nuc_mt_t64_tps_per_rec": float(m.group(3).replace(",", "")),
    }


def parse_nuc_rtt(path: pathlib.Path) -> dict[str, float]:
    """Parse docs/evidence/glm-windows-2026-10-30/tp/rtt/NOTES-nuc-usb-driver.txt."""
    text = path.read_text(encoding="utf-8")
    m_base = re.search(r"baseline, spin both ends\s+(\d+)", text)
    m_tuned = re.search(r"IMOD 0 \+ rx-usecs 5\s+\(3 runs\)\s+(\d+)-(\d+)", text)
    if not (m_base and m_tuned):
        raise ValueError(f"Could not parse baseline/tuned 16 KiB TCP RTT from {path}")
    stock_16k = float(m_base.group(1))
    tuned_lo = float(m_tuned.group(1))
    tuned_hi = float(m_tuned.group(2))
    tuned_mid = 0.5 * (tuned_lo + tuned_hi)
    # The measured 16 KiB + 16 KiB TCP RTT already includes 32 KiB of 10GbE wire
    # serialization (32,768 B / 1.18 GB/s = 27.8 us). Strip it to obtain the
    # zero-wire base RTT + USB overhead so wire_ms is never double-counted.
    wire_32k_us = (32768.0 / (TEN_GBE_PAYLOAD_GBS * 1e9)) * 1e6
    return {
        "nuc_tcp16k_stock_us": stock_16k,
        "nuc_tcp16k_tuned_lo_us": tuned_lo,
        "nuc_tcp16k_tuned_hi_us": tuned_hi,
        "nuc_tcp16k_tuned_mid_us": tuned_mid,
        "nuc_base_stock_us": stock_16k - wire_32k_us,
        "nuc_base_tuned_us": tuned_mid - wire_32k_us,
        "wire_32k_us": wire_32k_us,
    }


# ---------------------------------------------------------------------------
# 2. Hardware & model parameters (measured + explicitly cited)
# ---------------------------------------------------------------------------

# Effective TCP payload rate on 10GbE MTU 1500 (~94.5 % of 1.25 GB/s line rate)
TEN_GBE_PAYLOAD_GBS = 1.18
SPARK_BOND_MAX_GBS = 2.00     # Spark 2x10G LACP bond practical ceiling across flows
HUNDRED_GBE_RDMA_GBS = 11.5   # 100GbE RoCEv2 sensitivity baseline

# Documented evo-1 measurements (2026-12-19 ops benchmarks, Ryzen AI Max+ PRO 495,
# 192 GB LPDDR5X-8533: 180 GiB OS+UMA RAM, 4 GiB UMA + 160 GiB GTT = 164 GiB GPU-accessible
# with current ttm.pages_limit, PCIe 10GbE):
EVO1_MEASURED = {
    "os_ram_gib": 180.0,
    "gpu_ram_gib": 164.0,           # 4 GiB UMA + 160 GiB GTT (default ttm.pages_limit)
    "ping_rtt_us": 53.0,            # Spark <-> evo-1 ICMP 64 B ping avg
    "vk_d0_tg": 18.13,              # llama-bench Vulkan tg128 d0
    "vk_d32k_tg": 17.57,            # llama-bench Vulkan tg128 d32768
    "vk_server_short_tg": 18.95,    # llama-server Vulkan short prompt
    "vk_server_16k_tg": 18.24,      # llama-server Vulkan 15.6k prompt
    "vk_server_31k_tg": 17.91,      # llama-server Vulkan 31.2k prompt
    "vk_d0_pp": 254.97,             # llama-bench Vulkan pp2048 d0
    "vk_server_16k_pp": 216.9,      # llama-server Vulkan 15.6k prompt
    "vk_server_31k_pp": 169.7,      # llama-server Vulkan 31.2k prompt
    "hip_d0_tg": 17.00,             # llama-bench HIP tg128 d0
    "hip_d32k_tg": 13.86,           # llama-bench HIP tg128 d32768
    "hip_d128k_tg": 9.20,           # llama-bench HIP tg128 d131072
    "hip_d0_pp": 236.71,            # llama-bench HIP pp2048 d0
    "hip_server_16k_pp": 167.8,     # llama-server HIP 15.6k prompt
    "hip_server_16k_tg": 15.33,     # llama-server HIP 15.6k prompt
    "hip_server_31k_pp": 130.2,     # llama-server HIP 31.2k prompt
    "hip_server_31k_tg": 14.06,     # llama-server HIP 31.2k prompt
    "cpu_f53q_speedup_vs_nuc": 1.7, # 12 Zen 5 physical cores vs nuc2
}

SPARK_MEASURED = {
    "gpu_ram_gib": 108.0,           # 128 GB unified minus OS/CUDA overhead
    "bank_mib": 78000.0,
    "mmvq_ceiling_gbs": 227.0,
    "prefill_warm_16k_tps": 347.0,  # warm bank 16k prompt read (experiments.md)
    "prefill_msab_19k_tps": 235.0,  # msab 19k prompts (230-239 tok/s)
    "prefill_live_mixed_tps": 73.0, # live coding prefill under NVMe misses + decoders
    "nvme_read_gbs": 12.0,          # 10.9-12.7 GB/s measured
}

NUC_MEASURED = {
    "usable_ram_gib": 62.0,         # free -g on both nuc1 and nuc2
    "cpu_prefill_2048_full_model_tps": 22.0,
}


def build_models(spine: dict[str, float | int]) -> dict[str, dict]:
    """Construct model specs anchored directly to parsed spine & store sizes."""
    q2_dense_gb = float(spine["active_dense_mb"]) / 1000.0
    q2_part_dense_gb = float(spine["partitionable_dense_mb"]) / 1000.0
    q2_expert_gb = 2.82  # 42 trunk layers x 8 experts x ~8.4 MB

    # Q4 store: 190 GB across 43 MoE layers x 288 experts = 15.34 MB/record
    q4_rec_mb = 190_000.0 / (43 * 288)
    q4_expert_gb = (42 * 8 * q4_rec_mb) / 1000.0  # 5.15 GB
    q4_dense_gb = 8.90

    return {
        "flash_q2": {
            "name": "GLM-5.3-Flash UD-Q2_K_XL",
            "total_gib": 102.0,
            "dense_read_gb": q2_dense_gb,
            "part_dense_gb": q2_part_dense_gb,
            "head_gb": float(spine["output_mb"]) / 1000.0,
            "expert_read_gb": q2_expert_gb,
            "active_gb": q2_dense_gb + q2_expert_gb,
            "layers": int(spine["trunk_layers"]),
            "kda_layers": int(spine["kda_layers"]),
            "dsa_layers": int(spine["dsa_trunk_layers"]),
            "dense_ffn_layers": int(spine["dense_ffn_layers"]),
            "moe_layers": int(spine["moe_trunk_layers"]),
            "n_experts": 288,
            "top_k": 8,
            "n_embd": 4096,
            "hc_mult": 4,
        },
        "flash_q4": {
            "name": "GLM-5.3-Flash UD-Q4_K_XL",
            "total_gib": 182.0,
            "dense_read_gb": q4_dense_gb,
            "part_dense_gb": q4_dense_gb - 0.75,
            "head_gb": 0.55,
            "expert_read_gb": q4_expert_gb,
            "active_gb": q4_dense_gb + q4_expert_gb,
            "layers": 45,
            "kda_layers": 34,
            "dsa_layers": 11,
            "dense_ffn_layers": 3,
            "moe_layers": 42,
            "n_experts": 288,
            "top_k": 8,
            "n_embd": 4096,
            "hc_mult": 4,
        },
        "moe_2p8t": {
            "name": "2.8T MoE (Kimi K3.1 Pro class)",
            "total_gib": 1050.0,  # ~2.8T params at ~3 bpw
            "dense_read_gb": 16.0,
            "part_dense_gb": 15.0,
            "head_gb": 0.7,
            "expert_read_gb": 28.0,
            "active_gb": 44.0,    # brief: ~44 GB/token
            "layers": 64,
            "kda_layers": 48,
            "dsa_layers": 16,
            "dense_ffn_layers": 3,
            "moe_layers": 61,
            "n_experts": 384,
            "top_k": 8,
            "n_embd": 7168,
            "hc_mult": 4,
        },
    }


def hamilton_apportion(shares: list[float], total: int) -> list[int]:
    """Apportion `total` integer layers matching `shares` via largest remainder."""
    raw = [s * total for s in shares]
    floors = [int(math.floor(x)) for x in raw]
    rem = total - sum(floors)
    order = sorted(range(len(shares)), key=lambda i: (raw[i] - floors[i], raw[i]), reverse=True)
    for i in order[:rem]:
        floors[i] += 1
    assert sum(floors) == total
    return floors


# ---------------------------------------------------------------------------
# 3. Shape 1: Exact Tensor Parallelism (output-dimension split inside layers)
# ---------------------------------------------------------------------------

def tp_sync_budget(
    m: dict,
    partner_shares: list[float],
    n_streams: int,
    base_rtt_us: float,
    owner_link_gbs: float,
    split_shexp_down: bool = False,
    split_head: bool = False,
) -> dict[str, float]:
    """Derive exact sync count, owner TX+RX wire bytes, and link time from glm5-next.cpp.

    Star topology (owner <-> P partners over unicast TCP, half-duplex per sync):
      - Broadcast inputs (cur, cur_ffn) are unicast by the owner to each of P partners.
      - All-gather inputs (gated, kqv_out, h): partner i returns s_i * M to owner;
        owner unicasts (1 - s_i) * M back to partner i (smart delta-send).
      - Output row gathers (wo, down, MoE experts): owner RX = sum(s_i) * out_size.
    `base_rtt_us` MUST be wire-free base RTT (no double-counting of serialization).
    """
    P = len(partner_shares)
    S_p = sum(partner_shares)
    B = n_streams
    row_b = m["n_embd"] * 4  # 16,384 B for Flash

    kda_rtts = m["kda_layers"] * 2
    kda_tx = m["kda_layers"] * B * row_b * (P * 1.0 + (P - S_p) * 2.0)
    kda_rx = m["kda_layers"] * B * row_b * (S_p * 2.0 + S_p * 1.0)

    dsa_rtts = m["dsa_layers"] * 2
    dsa_tx = m["dsa_layers"] * B * row_b * (P * 1.0 + (P - S_p) * 4.0)
    dsa_rx = m["dsa_layers"] * B * row_b * (S_p * 4.0 + S_p * 1.0)

    dense_rtts = m["dense_ffn_layers"] * 2
    dense_tx = m["dense_ffn_layers"] * B * row_b * (P * 1.0 + (P - S_p) * 3.0)
    dense_rx = m["dense_ffn_layers"] * B * row_b * (S_p * 3.0 + S_p * 1.0)

    if split_shexp_down:
        moe_rtts = m["moe_layers"] * 2
        moe_tx = m["moe_layers"] * B * row_b * (P * 1.0 + (P - S_p) * 0.5)
        moe_rx = m["moe_layers"] * B * row_b * (S_p * (m["top_k"] + 1.0) + S_p * 0.5)
    else:
        moe_rtts = m["moe_layers"] * 1
        moe_tx = m["moe_layers"] * B * row_b * (P * 1.0)
        moe_rx = m["moe_layers"] * B * row_b * (S_p * (m["top_k"] + 1.0))

    head_rtts = 1 if split_head else 0
    head_tx = (B * P * row_b) if split_head else 0.0
    head_rx = (B * S_p * 154880 * 4) if split_head else 0.0

    total_rtts = kda_rtts + dsa_rtts + dense_rtts + moe_rtts + head_rtts
    total_tx = kda_tx + dsa_tx + dense_tx + moe_tx + head_tx
    total_rx = kda_rx + dsa_rx + dense_rx + moe_rx + head_rx
    total_bytes = total_tx + total_rx

    rtt_ms = total_rtts * base_rtt_us / 1000.0
    wire_ms = (total_bytes / (owner_link_gbs * 1e9)) * 1000.0
    return {
        "rtts": total_rtts,
        "tx_mib": total_tx / (1024.0 * 1024.0),
        "rx_mib": total_rx / (1024.0 * 1024.0),
        "bytes_mib": total_bytes / (1024.0 * 1024.0),
        "rtt_ms": rtt_ms,
        "wire_ms": wire_ms,
        "link_ms": rtt_ms + wire_ms,
    }


def model_shape1_tp(
    tok_a2: dict[str, float],
    owner_bw_gbs: float,
    partner_bws_gbs: list[float],
    barrier_base_rtt_us: float,
    owner_link_gbs: float,
    m: dict,
    n_streams: int = 1,
    split_head: bool = False,
) -> dict[str, float]:
    """Project Shape 1 (Exact TP) pass time and tok/s.

    `owner_link_gbs` is explicit (1.18 for single 10GbE NIC, 2.00 for Spark's
    2x10G LACP bond with >=2 partners, 11.5 for 100GbE RoCE).
    """
    total_bw = owner_bw_gbs + sum(partner_bws_gbs)
    partner_shares = [bw / total_bw for bw in partner_bws_gbs]
    total_partner_share = sum(partner_shares)

    if m["name"] == "GLM-5.3-Flash UD-Q2_K_XL":
        owner_fixed_ms = tok_a2["owner_no_head_ms"] if split_head else tok_a2["owner_with_head_ms"]
        part_1s_ms = tok_a2["partitionable_ms"] + (tok_a2["output_q4k_ms"] if split_head else 0.0)
        if n_streams == 1:
            part_ms = part_1s_ms
            fixed_ms = owner_fixed_ms
        else:
            part_ms = tok_a2["dense_gemv_ms"] * 1.05 + tok_a2["experts_ms"] * n_streams
            if split_head:
                part_ms += tok_a2["output_q4k_ms"] * 1.2
            fixed_ms = owner_fixed_ms * (1.0 + 0.15 * (n_streams - 1))
    else:
        dense_ms = (m["part_dense_gb"] / owner_bw_gbs) * 1000.0
        exp_ms = (m["expert_read_gb"] / owner_bw_gbs) * 1000.0
        layer_ratio = m["layers"] / 45.0
        fixed_ms = tok_a2["owner_with_head_ms"] * layer_ratio * (1.0 + 0.15 * (n_streams - 1))
        part_ms = dense_ms * (1.0 if n_streams == 1 else 1.05) + exp_ms * n_streams

    compute_ms = part_ms * (1.0 - total_partner_share)
    link = tp_sync_budget(
        m, partner_shares, n_streams, barrier_base_rtt_us, owner_link_gbs, split_head=split_head
    )

    pass_ms = fixed_ms + compute_ms + link["link_ms"]
    return {
        "partner_share": total_partner_share,
        "fixed_ms": fixed_ms,
        "compute_ms": compute_ms,
        "link_ms": link["link_ms"],
        "wire_mib": link["bytes_mib"],
        "rtts": link["rtts"],
        "pass_ms": pass_ms,
        "agg_tps": n_streams * 1000.0 / pass_ms,
        "per_stream_tps": 1000.0 / pass_ms,
    }


def model_shape1_prefill(
    partner_shares: list[float],
    owner_link_gbs: float,
    base_rtt_us: float,
    m: dict,
    ubatch: int = 2048,
    owner_compute_tps: float = 347.0,
    partner_compute_tps: float = 167.8,
) -> dict[str, float]:
    """Prompt reading for Shape 1 (Exact TP) on a 2048-token ubatch."""
    link = tp_sync_budget(m, partner_shares, ubatch, base_rtt_us, owner_link_gbs)
    s_p = sum(partner_shares)
    compute_s = max(
        (ubatch * (1.0 - s_p)) / owner_compute_tps,
        (ubatch * s_p) / max(partner_compute_tps, 1.0),
    )
    wire_s = link["link_ms"] / 1000.0
    total_s = compute_s + wire_s
    return {
        "wire_gib": link["bytes_mib"] / 1024.0,
        "wire_s": wire_s,
        "compute_s": compute_s,
        "total_s": total_s,
        "prefill_tps": ubatch / total_s,
    }


# ---------------------------------------------------------------------------
# 4. Shape 2: Layer-Range Pipeline Parallelism
# ---------------------------------------------------------------------------

def pipeline_hop_ms(n_tokens: int, m: dict, base_rtt_us: float, link_gbs: float) -> float:
    """One-way activation transfer of inpL [n_embd, hc_mult] f32 across one stage cut."""
    act_bytes = n_tokens * m["n_embd"] * m["hc_mult"] * 4  # 64 KiB/tok for Flash
    return (base_rtt_us / 2.0) / 1000.0 + (act_bytes / (link_gbs * 1e9)) * 1000.0


def stage_decode_ms(box: dict, share: float, m: dict, b_mb: int) -> float:
    """Compute one stage's decode time (ms) for a microbatch of b_mb distinct streams."""
    if box["kind"] == "nuc":
        dense_s = (m["dense_read_gb"] * share) / box["dense_bw_gbs"]
        exp_s = (m["expert_read_gb"] * share * b_mb) / box["expert_bw_gbs"]
        fixed_s = (0.024 * (m["layers"] / 45.0)) * share * (1.0 + 0.15 * (b_mb - 1))
        return (dense_s + exp_s + fixed_s) * 1000.0
    eff_gb = (m["dense_read_gb"] * (1.0 if b_mb == 1 else 1.03) + m["expert_read_gb"] * b_mb) * share
    return (eff_gb / box["decode_bw_gbs"]) * 1000.0


def model_shape2_pipeline(
    stage_boxes: list[dict],
    m: dict,
    n_streams: int,
    q2_active_gb: float,
    ubatch: int = 2048,
    prefill_chunks: int = 4,
) -> dict[str, object]:
    """Project Shape 2 (layer-range pipeline) with true-time-balanced integer layer counts.

    Balances layer counts inversely to each box's full-model 1-stream decode time
    (folding NUC fixed overhead into the balance), apportions integer layers via
    largest remainder so sum(layer_counts) == m["layers"], and applies both the
    stage capacity bound and the autoregressive causality bound:
        cycle_ms = max(sum(ticks), max(serial_latencies)).
    """
    n_stages = len(stage_boxes)
    total_ram = sum(b["ram_gib"] for b in stage_boxes)
    fits_ram = total_ram >= m["total_gib"] * 1.05

    # True 1-stream full-model decode rate per box (folding NUC fixed overhead)
    box_rates = [1000.0 / stage_decode_ms(b, 1.0, m, 1) for b in stage_boxes]
    rate_sum = sum(box_rates)
    ideal_shares = [r / rate_sum for r in box_rates]
    layer_counts = hamilton_apportion(ideal_shares, m["layers"])
    shares = [c / m["layers"] for c in layer_counts]

    hop_rtts = [b["base_rtt_us"] for b in stage_boxes[1:]]

    # 1-stream decode latency (serial across all stages)
    stage_1s_ms = [stage_decode_ms(b, sh, m, 1) for b, sh in zip(stage_boxes, shares)]
    link_1s_ms = sum(pipeline_hop_ms(1, m, rtt, TEN_GBE_PAYLOAD_GBS) for rtt in hop_rtts)
    link_1s_ms += (max(hop_rtts) / 2.0) / 1000.0 if hop_rtts else 0.0
    single_pass_ms = sum(stage_1s_ms) + link_1s_ms
    single_tps = 1000.0 / single_pass_ms

    best_agg = 0.0
    best_per_stream = 0.0
    best_mb_label = ""

    candidate_M = sorted(set(list(range(1, min(n_streams, n_stages) + 1)) + [n_streams]))
    for M in candidate_M:
        base_b, rem = divmod(n_streams, M)
        mb_sizes = [base_b + (1 if i < rem else 0) for i in range(M)]
        ticks = []
        serial_latencies = []
        for b_k in mb_sizes:
            stage_times = [stage_decode_ms(b, sh, m, b_k) for b, sh in zip(stage_boxes, shares)]
            hop_max = max((pipeline_hop_ms(b_k, m, rtt, TEN_GBE_PAYLOAD_GBS) for rtt in hop_rtts), default=0.0)
            hop_sum = sum(pipeline_hop_ms(b_k, m, rtt, TEN_GBE_PAYLOAD_GBS) for rtt in hop_rtts)
            ret_ms = (max(hop_rtts) / 2.0) / 1000.0 if hop_rtts else 0.0
            ticks.append(max(stage_times) + hop_max)
            serial_latencies.append(sum(stage_times) + hop_sum + ret_ms)

        cycle_ms = max(sum(ticks), max(serial_latencies))
        agg = n_streams * 1000.0 / cycle_ms
        per_s = 1000.0 / cycle_ms

        if agg > best_agg:
            best_agg = agg
            best_per_stream = per_s
            best_mb_label = (
                f"{M}x{mb_sizes[0]}" if len(set(mb_sizes)) == 1 else "+".join(str(x) for x in mb_sizes)
            )

    # Prompt reading (microbatched 2048-token ubatch split into prefill_chunks chunks,
    # and 16k prompt = 8 ubatches = 32 chunks for steady-state fill).
    chunk_toks = ubatch // prefill_chunks
    model_pf_scale = q2_active_gb / m["active_gb"]
    stage_pf_ms = []
    for b, sh in zip(stage_boxes, shares):
        stage_tps = (b["prefill_tps"] * model_pf_scale) / sh
        stage_pf_ms.append((chunk_toks / stage_tps) * 1000.0)

    pf_hop_ms = max((pipeline_hop_ms(chunk_toks, m, rtt, TEN_GBE_PAYLOAD_GBS) for rtt in hop_rtts), default=0.0)
    pf_1ub_ms = sum(stage_pf_ms) + (prefill_chunks - 1) * max(stage_pf_ms) + (n_stages - 1) * pf_hop_ms
    pf_1ub_tps = ubatch / (pf_1ub_ms / 1000.0)

    chunks_16k = prefill_chunks * 8
    pf_16k_ms = sum(stage_pf_ms) + (chunks_16k - 1) * max(stage_pf_ms) + (n_stages - 1) * pf_hop_ms
    pf_16k_tps = (ubatch * 8) / (pf_16k_ms / 1000.0)

    return {
        "n_stages": n_stages,
        "total_ram_gib": total_ram,
        "fits_ram": fits_ram,
        "shares": [round(x, 3) for x in shares],
        "layer_counts": layer_counts,
        "link_1s_ms": link_1s_ms,
        "single_pass_ms": single_pass_ms,
        "single_tps": single_tps,
        "multi_agg_tps": best_agg,
        "multi_per_stream_tps": best_per_stream,
        "mb_cfg": best_mb_label,
        "prefill_1ub_tps": pf_1ub_tps,
        "prefill_16k_tps": pf_16k_tps,
        "prefill_wire_mib_per_cut": (ubatch * m["n_embd"] * m["hc_mult"] * 4) / (1024.0 * 1024.0),
    }


# ---------------------------------------------------------------------------
# 5. Shape 3: Whole Replicas + Pairing behind glm-router
# ---------------------------------------------------------------------------

def replica_decode_tps(
    box: dict,
    n_streams: int,
    m: dict,
    msab3_p3: dict[str, dict[str, float]],
    nuc_stage: dict,
) -> tuple[float, float]:
    """Return (aggregate tok/s, per-stream tok/s) for one whole replica at n_streams."""
    if n_streams == 0:
        return 0.0, 0.0
    if box["kind"] == "spark" and m["name"] == "GLM-5.3-Flash UD-Q2_K_XL":
        if n_streams == 1:
            ms = 64.0  # msab3 S1 60-65 / D1 61-67 ms
        elif n_streams == 2:
            ms = msab3_p3["distinct 2"]["P3_ms"]
        elif n_streams == 3:
            ms = msab3_p3["distinct 3"]["P3_ms"]
        elif n_streams == 4:
            ms = msab3_p3["distinct 4"]["P3_ms"]
        else:
            ms = msab3_p3["distinct 4"]["P3_ms"] + (n_streams - 4) * 20.2
        return n_streams * 1000.0 / ms, 1000.0 / ms

    if box["kind"] == "evo" and m["name"] == "GLM-5.3-Flash UD-Q2_K_XL":
        eff_bw = m["active_gb"] * EVO1_MEASURED["vk_d0_tg"]
        eff_gb = m["dense_read_gb"] * (1.0 if n_streams == 1 else 1.03) + m["expert_read_gb"] * n_streams
        ms = (eff_gb / eff_bw) * 1000.0
        return n_streams * 1000.0 / ms, 1000.0 / ms

    if box["kind"] == "nuc_pair" and m["name"] == "GLM-5.3-Flash UD-Q2_K_XL":
        p = model_shape2_pipeline([nuc_stage, nuc_stage], m, n_streams, m["active_gb"])
        if n_streams == 1:
            return float(p["single_tps"]), float(p["single_tps"])
        return float(p["multi_agg_tps"]), float(p["multi_per_stream_tps"])

    return 0.0, 0.0


def best_router_allocation(
    replicas: list[dict],
    total_streams: int,
    m: dict,
    msab3_p3: dict[str, dict[str, float]],
    nuc_stage: dict,
) -> dict[str, object]:
    """Find the aggregate-optimal stream allocation across independent replicas."""
    best = None

    def rec(idx: int, rem: int, cur: list[int]) -> None:
        nonlocal best
        if idx == len(replicas) - 1:
            alloc = cur + [rem]
            agg = 0.0
            min_per = float("inf")
            max_per = 0.0
            per_list = []
            for r, k in zip(replicas, alloc):
                if k > 0:
                    a, p = replica_decode_tps(r, k, m, msab3_p3, nuc_stage)
                    agg += a
                    min_per = min(min_per, p)
                    max_per = max(max_per, p)
                    per_list.append((r["name"], k, round(a, 1), round(p, 1)))
            key = (round(agg, 3), round(min_per, 3))
            if best is None or key > best["key"]:
                best = {
                    "key": key,
                    "alloc": alloc,
                    "alloc_str": "+".join(str(k) for k in alloc if k > 0),
                    "agg_tps": agg,
                    "min_per_stream_tps": min_per,
                    "max_per_stream_tps": max_per,
                    "detail": per_list,
                }
            return
        for k in range(rem + 1):
            rec(idx + 1, rem - k, cur + [k])

    rec(0, total_streams, [])
    return best  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 6. Main driver: run all computations, assert invariants, print Markdown
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true", help="Emit JSON summary instead of Markdown")
    args = ap.parse_args()

    tok_a2 = parse_tokbreak_a2(REPO_ROOT / "docs/evidence/glm-windows-2026-10-30/kw/tokbreak-A2.txt")
    spine = parse_spine_inventory(REPO_ROOT / "docs/evidence/glm-windows-2026-10-30/flash-roofline/spine-and-rdbw.txt")
    msab_n78 = parse_msab_result(REPO_ROOT / "docs/evidence/glm-windows-2026-10-30/msab/N78/result.txt")
    msab_p = parse_msab_result(REPO_ROOT / "docs/evidence/glm-windows-2026-10-30/msab/P/result.txt")
    msab2_m2 = parse_msab_result(REPO_ROOT / "docs/evidence/glm-windows-2026-10-30/msab2/M2/result.txt")
    msab3 = parse_msab3_from_ledger(REPO_ROOT / "docs/experiments.md")
    nuc_exact = parse_exacttp_nuc(REPO_ROOT / "tools/exacttp/RESULT.md")
    f53q_q2 = parse_f53q_q2(REPO_ROOT / "docs/evidence/glm-windows-2026-10-30/f53q-q2/README.md")
    nuc_rtt = parse_nuc_rtt(REPO_ROOT / "docs/evidence/glm-windows-2026-10-30/tp/rtt/NOTES-nuc-usb-driver.txt")

    assert spine["trunk_layers"] == 45
    assert spine["kda_layers"] == 34 and spine["dsa_trunk_layers"] == 11
    assert spine["dense_ffn_layers"] == 3 and spine["moe_trunk_layers"] == 42
    assert abs(tok_a2["dense_gemv_ms"] - 29.277) < 0.05
    assert abs(tok_a2["experts_ms"] - 17.1255) < 0.05
    assert abs(tok_a2["owner_with_head_ms"] - 9.444) < 0.05

    models = build_models(spine)
    q2 = models["flash_q2"]
    q4 = models["flash_q4"]
    m28 = models["moe_2p8t"]

    # Partitionable GEMV BW: exact match between numerator (Q5_K+Q6_K+Q8_0 spine + routed experts)
    # and denominator (tokbreak-A2 partitionable_ms, excluding F32 router and Q4_K output head).
    spark_gemv_bw = (q2["part_dense_gb"] + q2["expert_read_gb"]) / (tok_a2["partitionable_ms"] / 1000.0)
    spark_whole_bw = q2["active_gb"] / (tok_a2["wall_ms"] / 1000.0)
    evo_vk_whole_bw = q2["active_gb"] * EVO1_MEASURED["vk_d0_tg"]
    evo_vk_srv_bw = q2["active_gb"] * EVO1_MEASURED["vk_server_short_tg"]
    evo_hip_d0_bw = q2["active_gb"] * EVO1_MEASURED["hip_d0_tg"]
    evo_hip_d32k_bw = q2["active_gb"] * EVO1_MEASURED["hip_d32k_tg"]
    evo_hip_d128k_bw = q2["active_gb"] * EVO1_MEASURED["hip_d128k_tg"]

    q2_rec_mb = (q2["expert_read_gb"] * 1000.0) / (42 * 8)
    nuc_q2_exp_bw = (q2_rec_mb / (f53q_q2["nuc_pair_k8_us"] / 1e6)) / 1000.0
    nuc_eff_decode_bw = q2["active_gb"] / (
        q2["dense_read_gb"] / nuc_exact["q5k_14t_gbs"] + q2["expert_read_gb"] / nuc_q2_exp_bw
    )

    msab3_regs = []
    for k in ("distinct 2", "distinct 3", "distinct 4", "19k context 2", "19k context 4"):
        r = msab3[k]
        msab3_regs.append((r["M4_ms"] / r["P3_ms"] - 1.0) * 100.0)
        if not math.isnan(r["P3b_ms"]):
            msab3_regs.append((r["M4b_ms"] / r["P3b_ms"] - 1.0) * 100.0)

    # Box definitions (explicit GPU-accessible RAM + wire-free base RTT)
    box_spark = {
        "name": "Spark",
        "kind": "spark",
        "ram_gib": SPARK_MEASURED["gpu_ram_gib"],
        "decode_bw_gbs": spark_whole_bw,
        "prefill_tps": SPARK_MEASURED["prefill_warm_16k_tps"],
        "base_rtt_us": 0.0,
    }
    box_evo_vk = {
        "name": "evo-1 (Vulkan)",
        "kind": "evo",
        "ram_gib": EVO1_MEASURED["gpu_ram_gib"],  # 164 GiB (4 UMA + 160 GTT)
        "decode_bw_gbs": evo_vk_whole_bw,
        "prefill_tps": EVO1_MEASURED["vk_server_16k_pp"],
        "base_rtt_us": EVO1_MEASURED["ping_rtt_us"],
    }
    box_evo_hip = {
        "name": "evo-1 (HIP)",
        "kind": "evo",
        "ram_gib": EVO1_MEASURED["gpu_ram_gib"],
        "decode_bw_gbs": evo_hip_d0_bw,
        "prefill_tps": EVO1_MEASURED["hip_server_16k_pp"],
        "base_rtt_us": EVO1_MEASURED["ping_rtt_us"],
    }
    box_nuc = {
        "name": "NUC",
        "kind": "nuc",
        "ram_gib": NUC_MEASURED["usable_ram_gib"],
        "decode_bw_gbs": nuc_eff_decode_bw,
        "dense_bw_gbs": nuc_exact["q5k_14t_gbs"],
        "expert_bw_gbs": nuc_q2_exp_bw,
        "prefill_tps": NUC_MEASURED["cpu_prefill_2048_full_model_tps"],
        "base_rtt_us": nuc_rtt["nuc_base_tuned_us"],  # wire-free base RTT + USB overhead
    }

    # --- Shape 1: Exact Tensor Parallelism ---
    # Old doc baseline (ideal 40 us, negligible wire)
    s1_doc_40us = model_shape1_tp(tok_a2, 220.0, [220.0], 40.0, 100.0, q2, n_streams=1)

    # Row 1: Spark + evo-1 (HIP, single 10GbE flow = 1.18 GB/s)
    s1_evo_hip_1s = model_shape1_tp(tok_a2, spark_gemv_bw, [evo_hip_d0_bw], EVO1_MEASURED["ping_rtt_us"], TEN_GBE_PAYLOAD_GBS, q2, n_streams=1)
    s1_evo_hip_d32k_1s = model_shape1_tp(tok_a2, spark_gemv_bw, [evo_hip_d32k_bw], EVO1_MEASURED["ping_rtt_us"], TEN_GBE_PAYLOAD_GBS, q2, n_streams=1)
    s1_evo_opt_1s = model_shape1_tp(tok_a2, spark_gemv_bw, [200.0], EVO1_MEASURED["ping_rtt_us"], TEN_GBE_PAYLOAD_GBS, q2, n_streams=1)
    s1_evo_roce_1s = model_shape1_tp(tok_a2, spark_gemv_bw, [200.0], 8.0, HUNDRED_GBE_RDMA_GBS, q2, n_streams=1)
    s1_evo_hip_4s = model_shape1_tp(tok_a2, spark_gemv_bw, [evo_hip_d0_bw], EVO1_MEASURED["ping_rtt_us"], TEN_GBE_PAYLOAD_GBS, q2, n_streams=4)

    # Row 1 exact marginals: +1 evo (Spark+2x evo on 20G bond), +1 NUC (Spark+evo+1 NUC on 20G bond, wire-free NUC base RTT)
    nuc_base_tuned = nuc_rtt["nuc_base_tuned_us"]
    nuc_base_stock = nuc_rtt["nuc_base_stock_us"]
    s1_r1_plus_evo_1s = model_shape1_tp(tok_a2, spark_gemv_bw, [evo_hip_d0_bw, evo_hip_d0_bw], EVO1_MEASURED["ping_rtt_us"], SPARK_BOND_MAX_GBS, q2, n_streams=1)
    s1_r1_plus_evo_4s = model_shape1_tp(tok_a2, spark_gemv_bw, [evo_hip_d0_bw, evo_hip_d0_bw], EVO1_MEASURED["ping_rtt_us"], SPARK_BOND_MAX_GBS, q2, n_streams=4)
    s1_r1_plus_nuc_1s = model_shape1_tp(tok_a2, spark_gemv_bw, [evo_hip_d0_bw, nuc_eff_decode_bw], max(EVO1_MEASURED["ping_rtt_us"], nuc_base_tuned), SPARK_BOND_MAX_GBS, q2, n_streams=1)
    s1_r1_plus_nuc_4s = model_shape1_tp(tok_a2, spark_gemv_bw, [evo_hip_d0_bw, nuc_eff_decode_bw], max(EVO1_MEASURED["ping_rtt_us"], nuc_base_tuned), SPARK_BOND_MAX_GBS, q2, n_streams=4)

    # Row 1b: all 4 boxes (Spark + evo-1 + 2 NUCs on Spark 20G bond, wire-free NUC base RTT)
    s1_4box_1s = model_shape1_tp(
        tok_a2, spark_gemv_bw, [evo_hip_d0_bw, nuc_eff_decode_bw, nuc_eff_decode_bw],
        max(EVO1_MEASURED["ping_rtt_us"], nuc_base_tuned), SPARK_BOND_MAX_GBS, q2, n_streams=1
    )
    s1_4box_stock_1s = model_shape1_tp(
        tok_a2, spark_gemv_bw, [evo_hip_d0_bw, nuc_eff_decode_bw, nuc_eff_decode_bw],
        max(EVO1_MEASURED["ping_rtt_us"], nuc_base_stock), SPARK_BOND_MAX_GBS, q2, n_streams=1
    )
    s1_4box_4s = model_shape1_tp(
        tok_a2, spark_gemv_bw, [evo_hip_d0_bw, nuc_eff_decode_bw, nuc_eff_decode_bw],
        max(EVO1_MEASURED["ping_rtt_us"], nuc_base_tuned), SPARK_BOND_MAX_GBS, q2, n_streams=4
    )
    # Row 1b exact marginals: +1 evo (5 boxes), +1 NUC (5 boxes)
    s1_4box_plus_evo_1s = model_shape1_tp(
        tok_a2, spark_gemv_bw, [evo_hip_d0_bw, evo_hip_d0_bw, nuc_eff_decode_bw, nuc_eff_decode_bw],
        max(EVO1_MEASURED["ping_rtt_us"], nuc_base_tuned), SPARK_BOND_MAX_GBS, q2, n_streams=1
    )
    s1_4box_plus_evo_4s = model_shape1_tp(
        tok_a2, spark_gemv_bw, [evo_hip_d0_bw, evo_hip_d0_bw, nuc_eff_decode_bw, nuc_eff_decode_bw],
        max(EVO1_MEASURED["ping_rtt_us"], nuc_base_tuned), SPARK_BOND_MAX_GBS, q2, n_streams=4
    )
    s1_4box_plus_nuc_1s = model_shape1_tp(
        tok_a2, spark_gemv_bw, [evo_hip_d0_bw, nuc_eff_decode_bw, nuc_eff_decode_bw, nuc_eff_decode_bw],
        max(EVO1_MEASURED["ping_rtt_us"], nuc_base_tuned), SPARK_BOND_MAX_GBS, q2, n_streams=1
    )
    s1_4box_plus_nuc_4s = model_shape1_tp(
        tok_a2, spark_gemv_bw, [evo_hip_d0_bw, nuc_eff_decode_bw, nuc_eff_decode_bw, nuc_eff_decode_bw],
        max(EVO1_MEASURED["ping_rtt_us"], nuc_base_tuned), SPARK_BOND_MAX_GBS, q2, n_streams=4
    )

    s1_pf_evo = model_shape1_prefill(
        [s1_evo_hip_1s["partner_share"]], TEN_GBE_PAYLOAD_GBS, EVO1_MEASURED["ping_rtt_us"], q2,
        owner_compute_tps=SPARK_MEASURED["prefill_warm_16k_tps"], partner_compute_tps=EVO1_MEASURED["hip_server_16k_pp"]
    )

    # 2.8T MoE on Shape 1: 7x evo-class (1,148 GiB GPU RAM, fits weights + KV!),
    # apples-to-apples at measured evo-1 HIP d0 BW (157.1 GB/s) and single PCIe 10GbE NIC (1.18 GB/s) vs 100G RoCE.
    s1_2p8t_10g_1s = model_shape1_tp(tok_a2, evo_hip_d0_bw, [evo_hip_d0_bw] * 6, EVO1_MEASURED["ping_rtt_us"], TEN_GBE_PAYLOAD_GBS, m28, n_streams=1)
    s1_2p8t_roce_1s = model_shape1_tp(tok_a2, evo_hip_d0_bw, [evo_hip_d0_bw] * 6, 8.0, HUNDRED_GBE_RDMA_GBS, m28, n_streams=1)

    # --- Shape 2: Layer-Range Pipeline ---
    # 2a: Homogeneous 2x evo-class (Vulkan) — exact by construction (requires a 2nd evo-class box)
    s2_2evo_4s = model_shape2_pipeline([box_evo_vk, box_evo_vk], q2, 4, q2["active_gb"])
    s2_2evo_6s = model_shape2_pipeline([box_evo_vk, box_evo_vk], q2, 6, q2["active_gb"])
    s2_3evo_4s = model_shape2_pipeline([box_evo_vk, box_evo_vk, box_evo_vk], q2, 4, q2["active_gb"])
    s2_3evo_6s = model_shape2_pipeline([box_evo_vk, box_evo_vk, box_evo_vk], q2, 6, q2["active_gb"])

    # 2b: Heterogeneous Spark + evo-1 (non-exact today; needs cross-ISA kernels)
    s2_2gpu = model_shape2_pipeline([box_spark, box_evo_vk], q2, 4, q2["active_gb"])
    s2_2gpu_6s = model_shape2_pipeline([box_spark, box_evo_vk], q2, 6, q2["active_gb"])
    s2_2gpu_hip = model_shape2_pipeline([box_spark, box_evo_hip], q2, 4, q2["active_gb"])
    s2_2gpu_plus_evo_4s = model_shape2_pipeline([box_spark, box_evo_vk, box_evo_vk], q2, 4, q2["active_gb"])
    s2_2gpu_plus_evo_6s = model_shape2_pipeline([box_spark, box_evo_vk, box_evo_vk], q2, 6, q2["active_gb"])
    s2_2gpu_plus_nuc_4s = model_shape2_pipeline([box_spark, box_evo_vk, box_nuc], q2, 4, q2["active_gb"])

    # 2c: All 4 owned boxes (heterogeneous, NUC drag)
    s2_4box = model_shape2_pipeline([box_spark, box_evo_vk, box_nuc, box_nuc], q2, 4, q2["active_gb"])
    s2_4box_plus_evo_4s = model_shape2_pipeline([box_spark, box_evo_vk, box_evo_vk, box_nuc, box_nuc], q2, 4, q2["active_gb"])
    s2_4box_plus_nuc_4s = model_shape2_pipeline([box_spark, box_evo_vk, box_nuc, box_nuc, box_nuc], q2, 4, q2["active_gb"])

    # 2-NUC homogeneous CPU pipeline (exact on x86)
    s2_2nuc = model_shape2_pipeline([box_nuc, box_nuc], q2, 4, q2["active_gb"])

    # Heavier models on Shape 2
    s2_q4_2evo = model_shape2_pipeline([box_evo_vk, box_evo_vk], q4, 4, q2["active_gb"])
    s2_q4_spark_evo = model_shape2_pipeline([box_spark, box_evo_vk], q4, 4, q2["active_gb"])
    s2_2p8t_7evo_4s = model_shape2_pipeline([box_evo_vk] * 7, m28, 4, q2["active_gb"])
    s2_2p8t_7evo_7s = model_shape2_pipeline([box_evo_vk] * 7, m28, 7, q2["active_gb"])
    assert s2_q4_2evo["fits_ram"] is True
    assert s2_q4_spark_evo["fits_ram"] is True
    assert s2_2p8t_7evo_7s["fits_ram"] is True

    # --- Shape 3: Whole Replicas + Pairing behind glm-router ---
    rep_spark = {"name": "Spark", "kind": "spark"}
    rep_evo = {"name": "evo-1", "kind": "evo"}
    rep_evo2 = {"name": "evo-2", "kind": "evo"}
    rep_nuc_pair = {"name": "nuc1+nuc2", "kind": "nuc_pair"}
    rep_nuc_pair2 = {"name": "nuc3+nuc4", "kind": "nuc_pair"}

    s3_spark_1s = replica_decode_tps(rep_spark, 1, q2, msab3, box_nuc)
    s3_spark_2s = replica_decode_tps(rep_spark, 2, q2, msab3, box_nuc)
    s3_spark_4s = replica_decode_tps(rep_spark, 4, q2, msab3, box_nuc)
    s3_evo_1s = replica_decode_tps(rep_evo, 1, q2, msab3, box_nuc)
    s3_evo_2s = replica_decode_tps(rep_evo, 2, q2, msab3, box_nuc)
    s3_evo_4s = replica_decode_tps(rep_evo, 4, q2, msab3, box_nuc)
    s3_nuc_pair_1s = replica_decode_tps(rep_nuc_pair, 1, q2, msab3, box_nuc)
    s3_nuc_pair_2s = replica_decode_tps(rep_nuc_pair, 2, q2, msab3, box_nuc)

    s3_2gpu_4s = best_router_allocation([rep_spark, rep_evo], 4, q2, msab3, box_nuc)
    s3_2gpu_6s = best_router_allocation([rep_spark, rep_evo], 6, q2, msab3, box_nuc)
    s3_4box_4s = best_router_allocation([rep_spark, rep_evo, rep_nuc_pair], 4, q2, msab3, box_nuc)
    s3_4box_6s = best_router_allocation([rep_spark, rep_evo, rep_nuc_pair], 6, q2, msab3, box_nuc)
    # Include rep_nuc_pair consistently in +1 evo and +1 NUC-pair marginals
    s3_plus_evo_4s = best_router_allocation([rep_spark, rep_evo, rep_evo2, rep_nuc_pair], 4, q2, msab3, box_nuc)
    s3_plus_evo_6s = best_router_allocation([rep_spark, rep_evo, rep_evo2, rep_nuc_pair], 6, q2, msab3, box_nuc)
    s3_plus_nucpair_6s = best_router_allocation([rep_spark, rep_evo, rep_nuc_pair, rep_nuc_pair2], 6, q2, msab3, box_nuc)
    s3_2plus2_agg = s3_spark_2s[0] + s3_evo_2s[0]

    # Pre-compute prose percentages so zero percentages are hand-calculated
    pct_s2_2gpu_vs_spark = (float(s2_2gpu["multi_agg_tps"]) / s3_spark_4s[0] - 1.0) * 100.0
    pct_s2_2gpu_vs_s3 = (float(s2_2gpu["multi_agg_tps"]) / float(s3_4box_4s["agg_tps"]) - 1.0) * 100.0
    pct_s2_3stage_6s_vs_2stage_6s = (float(s2_2gpu_plus_evo_6s["multi_agg_tps"]) / float(s2_2gpu_6s["multi_agg_tps"]) - 1.0) * 100.0
    pct_s2_3evo_6s_vs_2evo_6s = (float(s2_3evo_6s["multi_agg_tps"]) / float(s2_2evo_6s["multi_agg_tps"]) - 1.0) * 100.0
    pct_s3_4s_vs_spark = (float(s3_4box_4s["agg_tps"]) / s3_spark_4s[0] - 1.0) * 100.0
    ratio_pf_s2_vs_live = float(s2_2gpu["prefill_16k_tps"]) / SPARK_MEASURED["prefill_live_mixed_tps"]
    ratio_wire_tp_vs_pipe = (s1_pf_evo["wire_gib"] * 1024.0) / float(s2_2gpu["prefill_wire_mib_per_cut"])
    dsa_owner_ms = (float(spine["dsa_owner_mb"]) / 1000.0) / spark_gemv_bw * 1000.0

    summary = {
        "evidence": {
            "tokbreak_a2": tok_a2,
            "spine": spine,
            "q2_active_gb": round(q2["active_gb"], 2),
            "q4_active_gb": round(q4["active_gb"], 2),
            "dsa_owner_mb": round(float(spine["dsa_owner_mb"]), 1),
            "dsa_owner_ms": round(dsa_owner_ms, 2),
            "msab3_regression_pct_min": round(min(msab3_regs), 1),
            "msab3_regression_pct_max": round(max(msab3_regs), 1),
            "spark_gemv_bw_gbs": round(spark_gemv_bw, 1),
            "spark_whole_bw_gbs": round(spark_whole_bw, 1),
            "evo_vk_whole_bw_gbs": round(evo_vk_whole_bw, 1),
            "evo_vk_srv_bw_gbs": round(evo_vk_srv_bw, 1),
            "evo_hip_d0_bw_gbs": round(evo_hip_d0_bw, 1),
            "evo_hip_d32k_bw_gbs": round(evo_hip_d32k_bw, 1),
            "evo_hip_d128k_bw_gbs": round(evo_hip_d128k_bw, 1),
            "nuc_q2_exp_bw_gbs": round(nuc_q2_exp_bw, 1),
            "nuc_eff_decode_bw_gbs": round(nuc_eff_decode_bw, 1),
            "nuc_exact": nuc_exact,
            "f53q_q2": f53q_q2,
            "nuc_rtt": nuc_rtt,
            "msab3": msab3,
            "msab_n78": {k: msab_n78[k]["pass_ms_med"] for k in ("S1", "D1", "D2", "D3", "D4", "L2", "L4")},
            "msab_p": {k: msab_p[k]["pass_ms_med"] for k in ("S1", "D1", "D2", "D3", "D4", "L2", "L4")},
            "msab2_m2": {k: msab2_m2[k]["pass_ms_med"] for k in ("S1", "D1", "D2", "D3", "D4", "L2", "L4")},
        },
        "shape1_tp": {
            "doc_40us_220gbs": s1_doc_40us,
            "spark_evo_hip_1s": s1_evo_hip_1s,
            "spark_evo_hip_d32k_1s": s1_evo_hip_d32k_1s,
            "spark_evo_opt200_1s": s1_evo_opt_1s,
            "spark_evo_roce_1s": s1_evo_roce_1s,
            "spark_evo_hip_4s": s1_evo_hip_4s,
            "r1_plus_evo_1s": s1_r1_plus_evo_1s,
            "r1_plus_evo_4s": s1_r1_plus_evo_4s,
            "r1_plus_nuc_1s": s1_r1_plus_nuc_1s,
            "r1_plus_nuc_4s": s1_r1_plus_nuc_4s,
            "four_boxes_tuned_1s": s1_4box_1s,
            "four_boxes_stock_1s": s1_4box_stock_1s,
            "four_boxes_tuned_4s": s1_4box_4s,
            "four_boxes_plus_evo_1s": s1_4box_plus_evo_1s,
            "four_boxes_plus_evo_4s": s1_4box_plus_evo_4s,
            "four_boxes_plus_nuc_1s": s1_4box_plus_nuc_1s,
            "four_boxes_plus_nuc_4s": s1_4box_plus_nuc_4s,
            "prefill_2048": s1_pf_evo,
            "moe_2p8t_7box_10g_1s": s1_2p8t_10g_1s,
            "moe_2p8t_7box_roce_1s": s1_2p8t_roce_1s,
        },
        "shape2_pipeline": {
            "two_evo_hom_4s": s2_2evo_4s,
            "two_evo_hom_6s": s2_2evo_6s,
            "three_evo_hom_4s": s2_3evo_4s,
            "three_evo_hom_6s": s2_3evo_6s,
            "two_gpu_het_vk": s2_2gpu,
            "two_gpu_het_6s": s2_2gpu_6s,
            "two_gpu_het_hip": s2_2gpu_hip,
            "two_gpu_plus_evo_4s": s2_2gpu_plus_evo_4s,
            "two_gpu_plus_evo_6s": s2_2gpu_plus_evo_6s,
            "two_gpu_plus_nuc_4s": s2_2gpu_plus_nuc_4s,
            "four_box_het": s2_4box,
            "four_box_plus_evo_4s": s2_4box_plus_evo_4s,
            "four_box_plus_nuc_4s": s2_4box_plus_nuc_4s,
            "two_nuc": s2_2nuc,
            "q4_2evo": s2_q4_2evo,
            "q4_spark_evo": s2_q4_spark_evo,
            "moe_2p8t_7evo_4s": s2_2p8t_7evo_4s,
            "moe_2p8t_7evo_7s": s2_2p8t_7evo_7s,
        },
        "shape3_replicas": {
            "spark_only_1s": s3_spark_1s,
            "spark_only_2s": s3_spark_2s,
            "spark_only_4s": s3_spark_4s,
            "evo_only_1s": s3_evo_1s,
            "evo_only_2s": s3_evo_2s,
            "evo_only_4s": s3_evo_4s,
            "nuc_pair_1s": s3_nuc_pair_1s,
            "nuc_pair_2s": s3_nuc_pair_2s,
            "spark_evo_2plus2_agg": round(s3_2plus2_agg, 1),
            "spark_evo_4s": s3_2gpu_4s,
            "spark_evo_6s": s3_2gpu_6s,
            "four_boxes_4s": s3_4box_4s,
            "four_boxes_6s": s3_4box_6s,
            "plus_evo_4s": s3_plus_evo_4s,
            "plus_evo_6s": s3_plus_evo_6s,
            "plus_nucpair_6s": s3_plus_nucpair_6s,
        },
        "ratios": {
            "pct_s2_2gpu_vs_spark": round(pct_s2_2gpu_vs_spark, 1),
            "pct_s2_2gpu_vs_s3": round(pct_s2_2gpu_vs_s3, 1),
            "pct_s2_3stage_6s_vs_2stage_6s": round(pct_s2_3stage_6s_vs_2stage_6s, 1),
            "pct_s2_3evo_6s_vs_2evo_6s": round(pct_s2_3evo_6s_vs_2evo_6s, 1),
            "pct_s3_4s_vs_spark": round(pct_s3_4s_vs_spark, 1),
            "ratio_pf_s2_vs_live": round(ratio_pf_s2_vs_live, 2),
            "ratio_wire_tp_vs_pipe": round(ratio_wire_tp_vs_pipe, 1),
        },
    }

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print("## Verified Raw Inputs (parsed from repo evidence)")
    print()
    print(
        f"- Spark trace A2 (`kw/tokbreak-A2.txt`): wall {tok_a2['wall_ms']:.1f} ms "
        f"(kernel sum {tok_a2['kernel_sum_ms']:.1f} ms overlapping across CUDA streams = "
        f"{tok_a2['dense_gemv_ms']:.1f} ms dense GEMVs + {tok_a2['experts_ms']:.1f} ms routed experts + "
        f"{tok_a2['owner_with_head_ms']:.1f} ms owner-only incl. {tok_a2['output_q4k_ms']:.1f} ms output head); "
        f"partitionable GEMV BW {spark_gemv_bw:.1f} GB/s, whole-token BW {spark_whole_bw:.1f} GB/s."
    )
    print(
        f"- Flash trunk (`spine-and-rdbw.txt`): {spine['trunk_layers']} layers "
        f"({spine['kda_layers']} KDA + {spine['dsa_trunk_layers']} DSA; "
        f"{spine['dense_ffn_layers']} dense + {spine['moe_trunk_layers']} MoE), "
        f"active dense {q2['dense_read_gb']:.2f} GB ({q2['part_dense_gb']:.2f} GB quantized spine + "
        f"{spine['output_mb']/1000:.2f} GB head + {spine['trunk_f32_mb']/1000:.2f} GB F32 router/indexer) + "
        f"routed experts {q2['expert_read_gb']:.2f} GB = {q2['active_gb']:.2f} GB/tok "
        f"(Q4: {q4['active_gb']:.2f} GB/tok). DSA owner-kept weights (11 layers): {spine['dsa_owner_mb']:.1f} MB ({dsa_owner_ms:.2f} ms)."
    )
    print(
        f"- Spark prod `msab3` (bank 78000, no remote): distinct 2/3/4 = "
        f"{msab3['distinct 2']['P3_ms']:.1f} / {msab3['distinct 3']['P3_ms']:.1f} / {msab3['distinct 4']['P3_ms']:.1f} ms "
        f"({2000/msab3['distinct 2']['P3_ms']:.1f} / {3000/msab3['distinct 3']['P3_ms']:.1f} / {4000/msab3['distinct 4']['P3_ms']:.1f} tok/s agg); "
        f"remote tier regression +{min(msab3_regs):.0f}-{max(msab3_regs):.0f}%."
    )
    print(
        f"- evo-1 measured (2026-12-19): 180 GiB OS+UMA RAM ({EVO1_MEASURED['gpu_ram_gib']:.0f} GiB GPU-accessible = "
        f"4 GiB UMA + 160 GiB GTT); Vulkan {EVO1_MEASURED['vk_d0_tg']:.2f} tg / {EVO1_MEASURED['vk_server_short_tg']:.2f} server "
        f"({evo_vk_whole_bw:.0f}-{evo_vk_srv_bw:.0f} GB/s eff), 16k pp {EVO1_MEASURED['vk_server_16k_pp']:.1f}; "
        f"HIP {EVO1_MEASURED['hip_d0_tg']:.2f} d0 / {EVO1_MEASURED['hip_d32k_tg']:.2f} d32k / {EVO1_MEASURED['hip_d128k_tg']:.2f} d128k "
        f"({evo_hip_d0_bw:.0f} -> {evo_hip_d32k_bw:.0f} -> {evo_hip_d128k_bw:.0f} GB/s eff); 64 B ping RTT {EVO1_MEASURED['ping_rtt_us']:.0f} us."
    )
    print(
        f"- NUC measured: Q5_K exact {nuc_exact['q5k_14t_gbs']:.1f} GB/s (14T) / {nuc_exact['q5k_8t_gbs']:.1f} GB/s (8T) "
        f"of {nuc_exact['stream_14t_gbs']:.1f} GB/s; Q2 `f53q` {f53q_q2['nuc_pair_k8_us']:.0f} us/pair ({nuc_q2_exp_bw:.1f} GB/s) "
        f"-> blended {nuc_eff_decode_bw:.1f} GB/s; 16 KiB TCP RTT {nuc_rtt['nuc_tcp16k_stock_us']:.0f} us stock / "
        f"{nuc_rtt['nuc_tcp16k_tuned_lo_us']:.0f}-{nuc_rtt['nuc_tcp16k_tuned_hi_us']:.0f} us tuned "
        f"(wire-free base RTT after subtracting {nuc_rtt['wire_32k_us']:.1f} us 32 KiB serialization: "
        f"{nuc_base_stock:.1f} us stock / {nuc_base_tuned:.1f} us tuned)."
    )
    print()

    print("## Table 1: Three Shapes Side by Side — GLM-5.3-Flash UD-Q2_K_XL (today's 4 owned boxes + 2x evo-class reference)")
    print()
    print("| Shape (configuration) | 1 stream (tok/s) | 4 distinct streams agg [per-stream] | Prompt read, 16k / 2048-ub (tok/s) | +1 evo-class box (1s / 4s agg) | +1 NUC-class box (1s / 4s agg) | Fits 2.8T MoE (44 GB/tok)? |")
    print("|---|---|---|---|---|---|---|")

    print(
        f"| **Baseline: Spark alone** (bank 78000, prod `msab3`) "
        f"| {s3_spark_1s[0]:.1f} "
        f"| {s3_spark_4s[0]:.1f} [{s3_spark_4s[1]:.1f}] "
        f"| {SPARK_MEASURED['prefill_msab_19k_tps']:.0f} cold / {SPARK_MEASURED['prefill_live_mixed_tps']:.0f} live "
        f"| — "
        f"| — "
        f"| No (108 GiB RAM; NVMe wall) |"
    )

    # Row 1: Exact TP (Spark + evo-1)
    r1_de_1s = s1_r1_plus_evo_1s["per_stream_tps"] - s1_evo_hip_1s["per_stream_tps"]
    r1_de_4s = s1_r1_plus_evo_4s["agg_tps"] - s1_evo_hip_4s["agg_tps"]
    r1_dn_1s = s1_r1_plus_nuc_1s["per_stream_tps"] - s1_evo_hip_1s["per_stream_tps"]
    r1_dn_4s = s1_r1_plus_nuc_4s["agg_tps"] - s1_evo_hip_4s["agg_tps"]
    print(
        f"| **1. Exact TP** (Spark + evo-1 HIP, 10GbE; needs AMD exact kernels) "
        f"| {s1_evo_hip_1s['per_stream_tps']:.1f} ({s1_evo_hip_d32k_1s['per_stream_tps']:.1f} @32k) "
        f"| {s1_evo_hip_4s['agg_tps']:.1f} [{s1_evo_hip_4s['per_stream_tps']:.1f}] "
        f"| {s1_pf_evo['prefill_tps']:.0f} ({s1_pf_evo['wire_gib']:.1f} GiB wire!) "
        f"| {r1_de_1s:+.1f} / {r1_de_4s:+.1f} (20G bond star TX) "
        f"| {r1_dn_1s:+.1f} / {r1_dn_4s:+.1f} (USB base RTT) "
        f"| Only w/ RoCE (<10 us): {s1_2p8t_roce_1s['per_stream_tps']:.1f} 1s (10GbE: {s1_2p8t_10g_1s['per_stream_tps']:.1f}) |"
    )

    # Row 1b: Exact TP (all 4 boxes)
    r1b_de_1s = s1_4box_plus_evo_1s["per_stream_tps"] - s1_4box_1s["per_stream_tps"]
    r1b_de_4s = s1_4box_plus_evo_4s["agg_tps"] - s1_4box_4s["agg_tps"]
    r1b_dn_1s = s1_4box_plus_nuc_1s["per_stream_tps"] - s1_4box_1s["per_stream_tps"]
    r1b_dn_4s = s1_4box_plus_nuc_4s["agg_tps"] - s1_4box_4s["agg_tps"]
    print(
        f"| **1b. Exact TP** (all 4 boxes, USB tuned {nuc_base_tuned:.0f} us base) "
        f"| {s1_4box_1s['per_stream_tps']:.1f} ({s1_4box_stock_1s['per_stream_tps']:.1f} stock) "
        f"| {s1_4box_4s['agg_tps']:.1f} [{s1_4box_4s['per_stream_tps']:.1f}] "
        f"| <{s1_pf_evo['prefill_tps']:.0f} (wire-bound) "
        f"| {r1b_de_1s:+.1f} / {r1b_de_4s:+.1f} (star TX wall) "
        f"| {r1b_dn_1s:+.1f} / {r1b_dn_4s:+.1f} (star TX wall) "
        f"| No on 10GbE/USB |"
    )

    # Row 2a: Homogeneous 2x evo-class pipeline (exact by construction; needs 2nd evo-class box)
    r2a_de_1s = float(s2_3evo_4s["single_tps"]) - float(s2_2evo_4s["single_tps"])
    if abs(r2a_de_1s) < 0.05:
        r2a_de_1s = 0.0
    r2a_de_4s = float(s2_3evo_4s["multi_agg_tps"]) - float(s2_2evo_4s["multi_agg_tps"])
    r2a_de_6s = float(s2_3evo_6s["multi_agg_tps"]) - float(s2_2evo_6s["multi_agg_tps"])
    print(
        f"| **2a. Layer Pipeline** (2x evo-class Vulkan, **exact**; needs 2nd evo) "
        f"| {s2_2evo_4s['single_tps']:.1f} "
        f"| {s2_2evo_4s['multi_agg_tps']:.1f} [{s2_2evo_4s['multi_per_stream_tps']:.1f}] ({s2_2evo_4s['mb_cfg']}) "
        f"| {s2_2evo_4s['prefill_16k_tps']:.0f} (16k) / {s2_2evo_4s['prefill_1ub_tps']:.0f} (2k) "
        f"| {r2a_de_1s:+.1f} / {r2a_de_4s:+.1f} ({r2a_de_6s:+.1f} @6s: {s2_2evo_6s['multi_agg_tps']:.1f}->{s2_3evo_6s['multi_agg_tps']:.1f}) "
        f"| hurts GPU stage (use NUC-only) "
        f"| **Yes**: 7x evo = {s2_2p8t_7evo_4s['single_tps']:.1f} 1s / {s2_2p8t_7evo_7s['multi_agg_tps']:.1f} @7s |"
    )

    # Row 2b: Heterogeneous Spark + evo-1 pipeline (today's GPUs, NON-EXACT today)
    r2b_de_1s = float(s2_2gpu_plus_evo_4s["single_tps"]) - float(s2_2gpu["single_tps"])
    r2b_de_4s = float(s2_2gpu_plus_evo_4s["multi_agg_tps"]) - float(s2_2gpu["multi_agg_tps"])
    r2b_de_6s = float(s2_2gpu_plus_evo_6s["multi_agg_tps"]) - float(s2_2gpu_6s["multi_agg_tps"])
    r2b_dn_1s = float(s2_2gpu_plus_nuc_4s["single_tps"]) - float(s2_2gpu["single_tps"])
    r2b_dn_4s = float(s2_2gpu_plus_nuc_4s["multi_agg_tps"]) - float(s2_2gpu["multi_agg_tps"])
    print(
        f"| **2b. Layer Pipeline** (Spark + evo-1, **non-exact**; needs cross-ISA) "
        f"| {s2_2gpu['single_tps']:.1f} ({s2_2gpu_hip['single_tps']:.1f} HIP) "
        f"| {s2_2gpu['multi_agg_tps']:.1f} [{s2_2gpu['multi_per_stream_tps']:.1f}] ({s2_2gpu['mb_cfg']}) "
        f"| {s2_2gpu['prefill_16k_tps']:.0f} (16k) / {s2_2gpu['prefill_1ub_tps']:.0f} (2k) "
        f"| {r2b_de_1s:+.1f} / {r2b_de_4s:+.1f} ({r2b_de_6s:+.1f} @6s: {s2_2gpu_6s['multi_agg_tps']:.1f}->{s2_2gpu_plus_evo_6s['multi_agg_tps']:.1f}) "
        f"| {r2b_dn_1s:+.1f} / {r2b_dn_4s:+.1f} (NUC drag) "
        f"| Only w/ homogeneous GPU stages |"
    )

    # Row 2c: All 4 owned boxes pipeline (heterogeneous + NUC drag)
    r2c_de_1s = float(s2_4box_plus_evo_4s["single_tps"]) - float(s2_4box["single_tps"])
    r2c_de_4s = float(s2_4box_plus_evo_4s["multi_agg_tps"]) - float(s2_4box["multi_agg_tps"])
    r2c_dn_1s = float(s2_4box_plus_nuc_4s["single_tps"]) - float(s2_4box["single_tps"])
    r2c_dn_4s = float(s2_4box_plus_nuc_4s["multi_agg_tps"]) - float(s2_4box["multi_agg_tps"])
    print(
        f"| **2c. Layer Pipeline** (all 4 boxes, {'/'.join(str(x) for x in s2_4box['layer_counts'])} L; non-exact) "
        f"| {s2_4box['single_tps']:.1f} (NUC drag) "
        f"| {s2_4box['multi_agg_tps']:.1f} [{s2_4box['multi_per_stream_tps']:.1f}] ({s2_4box['mb_cfg']}) "
        f"| {s2_4box['prefill_16k_tps']:.0f} (NUC CPU wall) "
        f"| {r2c_de_1s:+.1f} / {r2c_de_4s:+.1f} "
        f"| {r2c_dn_1s:+.1f} / {r2c_dn_4s:+.1f} "
        f"| Only w/ matched GPU stages |"
    )

    # Row 3: Whole Replicas + Pair behind glm-router
    r3_de_4s = float(s3_plus_evo_4s["agg_tps"]) - float(s3_4box_4s["agg_tps"])
    r3_de_6s = float(s3_plus_evo_6s["agg_tps"]) - float(s3_4box_6s["agg_tps"])
    r3_nucpair_vs_2gpu_6s = float(s3_4box_6s["agg_tps"]) - float(s3_2gpu_6s["agg_tps"])
    r3_2nd_nucpair_6s = float(s3_plus_nucpair_6s["agg_tps"]) - float(s3_4box_6s["agg_tps"])
    s3_alloc_desc = "+".join(f"{k}({n})" for n, k, _, _ in s3_4box_4s["detail"])  # type: ignore[index]
    print(
        f"| **3. Whole Replicas + Pair** (Spark + evo-1 + nuc1+2) "
        f"| {s3_evo_1s[0]:.1f} (evo) / {s3_spark_1s[0]:.1f} (Spark) "
        f"| {s3_4box_4s['agg_tps']:.1f} [{s3_4box_4s['min_per_stream_tps']:.1f}–{s3_4box_4s['max_per_stream_tps']:.1f}] ({s3_alloc_desc}; 2+2={s3_2plus2_agg:.1f}) "
        f"| {EVO1_MEASURED['vk_server_16k_pp']:.0f} (1p) / {EVO1_MEASURED['vk_server_16k_pp'] + SPARK_MEASURED['prefill_msab_19k_tps'] + float(s2_2nuc['prefill_16k_tps']):.0f} (3p agg) "
        f"| +0.0 / {r3_de_4s:+.1f} ({r3_de_6s:+.1f} @6s: {s3_4box_6s['agg_tps']:.1f}->{s3_plus_evo_6s['agg_tps']:.1f}) "
        f"| +0 alone (pair: {r3_nucpair_vs_2gpu_6s:+.1f} @6s; 2nd pair {r3_2nd_nucpair_6s:+.1f} @6s; +{s3_nuc_pair_2s[0]:.1f} saturated) "
        f"| **No** (model > any 1 box) |"
    )
    print()

    print("## Table 2: Exact TP Reality Check (`EXACT_TENSOR_PARALLEL.md` vs measured `evo-1`)")
    print()
    print("| Case | Partner BW (GB/s) | Link model (wire-free base + NIC) | Syncs | Wire (MiB/pass) | Fixed + Compute + Link (ms) | Total (ms) | Speed (tok/s) |")
    print("|---|---|---|---|---|---|---|---|")
    for label, d, pbw, ldesc in [
        ("Old doc projection (Halo 220, 40 us, no wire)", s1_doc_40us, 220.0, "40 us ideal"),
        ("Spark + evo-1 HIP d0 (1 stream, 10GbE)", s1_evo_hip_1s, evo_hip_d0_bw, "53 us + 1.18 GB/s"),
        ("Spark + evo-1 HIP d32k (1 stream, 10GbE)", s1_evo_hip_d32k_1s, evo_hip_d32k_bw, "53 us + 1.18 GB/s"),
        ("Spark + evo-1 optimistic 200 GB/s (1s, 10GbE)", s1_evo_opt_1s, 200.0, "53 us + 1.18 GB/s"),
        ("Spark + 2x evo-1 HIP d0 (1s, 20G bond star TX)", s1_r1_plus_evo_1s, 2 * evo_hip_d0_bw, "53 us + 2.0 GB/s"),
        ("Spark + evo-1 + 2 NUCs (1s, USB tuned)", s1_4box_1s, evo_hip_d0_bw + 2 * nuc_eff_decode_bw, f"{nuc_base_tuned:.0f} us + 2.0 GB/s"),
        ("Spark + evo-1 + 2 NUCs (1s, USB stock)", s1_4box_stock_1s, evo_hip_d0_bw + 2 * nuc_eff_decode_bw, f"{nuc_base_stock:.0f} us + 2.0 GB/s"),
        ("Spark + evo-1 HIP d0 (4 distinct streams, 10GbE)", s1_evo_hip_4s, evo_hip_d0_bw, "53 us + 1.18 GB/s"),
        ("Spark + evo-1 200 GB/s (1s, 100GbE RoCE 8 us)", s1_evo_roce_1s, 200.0, "8 us + 11.5 GB/s"),
    ]:
        print(
            f"| {label} | {pbw:.0f} | {ldesc} | {d['rtts']} | {d['wire_mib']:.2f} "
            f"| {d['fixed_ms']:.1f} + {d['compute_ms']:.1f} + {d['link_ms']:.1f} "
            f"| {d['pass_ms']:.1f} | **{d['agg_tps']:.1f}** ({d['per_stream_tps']:.1f}/s) |"
        )
    print()

    print("## Table 3: Heavier Models (Flash UD-Q4_K_XL & 2.8T MoE @ 44 GB/token)")
    print()
    print("| Model & Cluster | GPU RAM vs Weights | Shape 3 (Replicas) | Shape 2 (Pipeline, Vulkan 168 GB/s) | Shape 1 (Exact TP, HIP 157 GB/s) |")
    print("|---|---|---|---|---|")
    print(
        f"| **Flash Q4** ({q4['total_gib']:.0f} GiB, {q4['active_gb']:.1f} GB/tok) on 2x evo-class "
        f"| {s2_q4_2evo['total_ram_gib']:.0f} GiB ({s2_q4_2evo['total_ram_gib']-q4['total_gib']:.0f} GiB KV, 0 NVMe) "
        f"| Does not fit 1 box ({q4['total_gib']:.0f} > {EVO1_MEASURED['gpu_ram_gib']:.0f} GiB GPU RAM) "
        f"| **{s2_q4_2evo['single_tps']:.1f}** 1s / **{s2_q4_2evo['multi_agg_tps']:.1f}** @4s ({s2_q4_2evo['mb_cfg']}, **exact**) "
        f"| Needs AMD exact kernels + RoCE |"
    )
    print(
        f"| **Flash Q4** ({q4['total_gib']:.0f} GiB, {q4['active_gb']:.1f} GB/tok) on Spark + evo-1 "
        f"| {s2_q4_spark_evo['total_ram_gib']:.0f} GiB ({s2_q4_spark_evo['total_ram_gib']-q4['total_gib']:.0f} GiB KV, 0 NVMe) "
        f"| Does not fit 1 box "
        f"| {s2_q4_spark_evo['single_tps']:.1f} 1s / {s2_q4_spark_evo['multi_agg_tps']:.1f} @4s (non-exact; needs cross-ISA) "
        f"| Same cross-ISA barrier + 10GbE wall |"
    )
    print(
        f"| **2.8T MoE** (~{m28['total_gib']:.0f} GiB, {m28['active_gb']:.0f} GB/tok) on 7x evo-class "
        f"| {s2_2p8t_7evo_7s['total_ram_gib']:.0f} GiB ({s2_2p8t_7evo_7s['total_ram_gib']-m28['total_gib']:.0f} GiB KV, 0 NVMe) "
        f"| **Impossible** (6x+ larger than any box) "
        f"| **{s2_2p8t_7evo_4s['single_tps']:.1f}** 1s / **{s2_2p8t_7evo_7s['multi_agg_tps']:.1f}** @7s ({s2_2p8t_7evo_7s['mb_cfg']}, **exact**) "
        f"| 10GbE (1.18 GB/s): {s1_2p8t_10g_1s['per_stream_tps']:.1f} 1s (prefill dead) / **RoCE: {s1_2p8t_roce_1s['per_stream_tps']:.1f} 1s** |"
    )
    print()

    print("## Supporting Script-Computed Figures & Ratios (for prose citations)")
    print()
    print(f"- Shape 1 (Spark + evo-1 HIP d0, 10GbE): 1s={s1_evo_hip_1s['per_stream_tps']:.1f} tok/s ({s1_evo_hip_1s['pass_ms']:.1f} ms = {s1_evo_hip_1s['fixed_ms']:.1f} fixed + {s1_evo_hip_1s['compute_ms']:.1f} compute + {s1_evo_hip_1s['link_ms']:.1f} link); wire={s1_evo_hip_1s['wire_mib']:.2f} MiB (1s), {s1_evo_hip_4s['wire_mib']:.2f} MiB (4s), {s1_pf_evo['wire_gib']:.2f} GiB (2048-tok prefill -> {s1_pf_evo['wire_s']:.1f} s wire + {s1_pf_evo['compute_s']:.1f} s compute = {s1_pf_evo['prefill_tps']:.0f} tok/s). Wire ratio TP/Pipeline = {ratio_wire_tp_vs_pipe:.0f}x.")
    print(f"- Shape 1 (4 boxes -> +1 evo / +1 NUC): 4-box 1s={s1_4box_1s['per_stream_tps']:.1f} (stock {s1_4box_stock_1s['per_stream_tps']:.1f}), 4s={s1_4box_4s['agg_tps']:.1f}; +1 evo = {r1b_de_1s:+.1f} / {r1b_de_4s:+.1f}; +1 NUC = {r1b_dn_1s:+.1f} / {r1b_dn_4s:+.1f}.")
    print(f"- Shape 2 (2x evo-class homogeneous): layers={s2_2evo_4s['layer_counts']}, link_1s={s2_2evo_4s['link_1s_ms']:.3f} ms, 1s={s2_2evo_4s['single_tps']:.1f}, 4s={s2_2evo_4s['multi_agg_tps']:.1f} [{s2_2evo_4s['multi_per_stream_tps']:.1f}], 6s={s2_2evo_6s['multi_agg_tps']:.1f} -> 3x evo 6s={s2_3evo_6s['multi_agg_tps']:.1f} ({pct_s2_3evo_6s_vs_2evo_6s:+.1f}%), 16k pp={s2_2evo_4s['prefill_16k_tps']:.0f} -> 3x evo {s2_3evo_4s['prefill_16k_tps']:.0f} tok/s.")
    print(f"- Shape 2 (Spark+evo-1 heterogeneous): layers={s2_2gpu['layer_counts']}, link_1s={s2_2gpu['link_1s_ms']:.3f} ms, prefill_wire_per_cut={s2_2gpu['prefill_wire_mib_per_cut']:.0f} MiB ({s2_2gpu['prefill_wire_mib_per_cut']*1024*1024/(TEN_GBE_PAYLOAD_GBS*1e9)*1000:.0f} ms wire); 4s={s2_2gpu['multi_agg_tps']:.1f} ({pct_s2_2gpu_vs_spark:+.1f}% vs Spark, {pct_s2_2gpu_vs_s3:+.1f}% vs Shape 3); 6s={s2_2gpu_6s['multi_agg_tps']:.1f} -> +1 evo {s2_2gpu_plus_evo_6s['multi_agg_tps']:.1f} ({pct_s2_3stage_6s_vs_2stage_6s:+.1f}%), 16k pp={s2_2gpu['prefill_16k_tps']:.0f} ({ratio_pf_s2_vs_live:.1f}x live Spark) -> +1 evo {s2_2gpu_plus_evo_4s['prefill_16k_tps']:.0f} tok/s.")
    print(f"- Shape 2 (4-stage Spark+evo-1+2 NUCs): layers={s2_4box['layer_counts']}, link_1s={s2_4box['link_1s_ms']:.3f} ms, 1s={s2_4box['single_tps']:.1f} ({s2_4box['single_pass_ms']:.1f} ms), 4s={s2_4box['multi_agg_tps']:.1f} [{s2_4box['multi_per_stream_tps']:.1f}], 16k pp={s2_4box['prefill_16k_tps']:.0f} tok/s.")
    print(f"- Shape 2/3 (nuc1+nuc2 paired 2-stage CPU replica, 124 GiB): layers={s2_2nuc['layer_counts']}, 1s={s3_nuc_pair_1s[0]:.1f} tok/s ({s2_2nuc['single_pass_ms']:.1f} ms), 2s={s3_nuc_pair_2s[0]:.1f} [{s3_nuc_pair_2s[1]:.1f}], 16k pp={s2_2nuc['prefill_16k_tps']:.0f} tok/s.")
    print(f"- Shape 3 (replicas): Spark 1/2/4s = {s3_spark_1s[0]:.1f} / {s3_spark_2s[0]:.1f} [{s3_spark_2s[1]:.1f}] / {s3_spark_4s[0]:.1f} [{s3_spark_4s[1]:.1f}]; evo-1 Vulkan est 1/2/4s = {s3_evo_1s[0]:.1f} / {s3_evo_2s[0]:.1f} [{s3_evo_2s[1]:.1f}] / {s3_evo_4s[0]:.1f} [{s3_evo_4s[1]:.1f}]; 4-box 4s={s3_4box_4s['agg_tps']:.1f} ({pct_s3_4s_vs_spark:+.1f}% vs Spark), 2-GPU 6s={s3_2gpu_6s['agg_tps']:.1f}, 4-box 6s={s3_4box_6s['agg_tps']:.1f} (NUC pair adds {r3_nucpair_vs_2gpu_6s:+.1f} @6s); +1 evo 4s={s3_plus_evo_4s['agg_tps']:.1f} [{s3_plus_evo_4s['min_per_stream_tps']:.1f}-{s3_plus_evo_4s['max_per_stream_tps']:.1f}], 6s={s3_plus_evo_6s['agg_tps']:.1f} ({r3_de_6s:+.1f}).")
    print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
