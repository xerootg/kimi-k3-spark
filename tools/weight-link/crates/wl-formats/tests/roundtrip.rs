use std::collections::BTreeSet;
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::Path;

use wl_core::{
    HardwareRates, KernelLayout, QuantType, TierBudgets, TierKind, WorkerSpec, anchor_row,
    checked_align_up,
};
use wl_formats::{
    FormatError, K3LnkFile, LinkRequest, VerifyReport, WorkerMirrorConfig, link_k3obj_to_k3lnk,
    pack_gguf_to_k3obj, verify_k3lnk,
};
use wl_trellis::hash_row_in_layout;

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    push_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

struct TensorDef<'a> {
    name: &'a str,
    dims: &'a [u64],
    quant: QuantType,
    data: Vec<u8>,
}

fn write_synthetic_gguf(
    path: &Path,
    arch: Option<&str>,
    tensors: &[TensorDef<'_>],
) -> Result<(), Box<dyn Error>> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    push_u32(&mut hdr, 3);
    push_u64(&mut hdr, tensors.len() as u64);
    let n_kv = 1 + u64::from(arch.is_some());
    push_u64(&mut hdr, n_kv);

    if let Some(a) = arch {
        push_gguf_str(&mut hdr, "general.architecture");
        push_u32(&mut hdr, 8);
        push_gguf_str(&mut hdr, a);
    }
    push_gguf_str(&mut hdr, "general.alignment");
    push_u32(&mut hdr, 4);
    push_u32(&mut hdr, 64);

    let mut rel_off = 0u64;
    for t in tensors {
        push_gguf_str(&mut hdr, t.name);
        push_u32(&mut hdr, t.dims.len() as u32);
        for &d in t.dims {
            push_u64(&mut hdr, d);
        }
        push_u32(&mut hdr, t.quant.as_u32());
        push_u64(&mut hdr, rel_off);
        rel_off = checked_align_up(rel_off + t.data.len() as u64, 64)?;
    }

    let data_start = checked_align_up(hdr.len() as u64, 64)? as usize;
    let mut full = vec![0u8; data_start + rel_off as usize];
    full[..hdr.len()].copy_from_slice(&hdr);

    let mut cur = 0usize;
    for t in tensors {
        full[data_start + cur..data_start + cur + t.data.len()].copy_from_slice(&t.data);
        cur = checked_align_up((cur + t.data.len()) as u64, 64)? as usize;
    }

    fs::write(path, full)?;
    Ok(())
}

fn make_trellis_tensor_bytes(
    quant: QuantType,
    cols: u32,
    rows: u32,
    n_expert: u32,
    seed: u32,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let rb = quant.row_bytes(cols)? as usize;
    let total = rb * (rows as usize) * (n_expert as usize);
    let mut data = vec![0u8; total];
    for e in 0..n_expert {
        for r in 0..rows {
            let off = ((e as usize) * (rows as usize) + (r as usize)) * rb;
            let row = &mut data[off..off + rb];
            let scale = 0.01 + ((e as f32) * 0.001) + ((r as f32) * 0.0001);
            row[..4].copy_from_slice(&scale.to_le_bytes());
            for (i, b) in row[4..].iter_mut().enumerate() {
                *b = ((seed.wrapping_mul(31))
                    ^ (e.wrapping_mul(17))
                    ^ (r.wrapping_mul(13))
                    ^ (i as u32)) as u8;
            }
        }
    }
    Ok(data)
}

fn write_routing_trace(
    path: &Path,
    layer_ids: &[u32],
    hot_experts: &[(u32, u32, u32)],
) -> Result<(), Box<dyn Error>> {
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)?;
    // Kind 0/1 decode selections
    for &(layer, expert, count) in hot_experts {
        for _ in 0..count {
            f.write_all(&(layer as i32).to_le_bytes())?;
            f.write_all(&1_i32.to_le_bytes())?;
            f.write_all(&0_i32.to_le_bytes())?;
            f.write_all(&(expert as i32).to_le_bytes())?;
        }
    }
    // Kind 2 prefill record (must NOT inflate decode weights)
    if let Some(&l) = layer_ids.first() {
        f.write_all(&(l as i32).to_le_bytes())?;
        f.write_all(&2_i32.to_le_bytes())?;
        f.write_all(&2_i32.to_le_bytes())?;
        f.write_all(&0_i32.to_le_bytes())?;
        f.write_all(&1_i32.to_le_bytes())?;
    }
    // Truncated trailing live record (5 bytes < 12-byte header) must stop gracefully
    f.write_all(&[1, 2, 3, 4, 5])?;
    f.sync_all()?;
    Ok(())
}

#[test]
fn split_gguf_pack_link_cache_hit_trace_invalidation_f53q_and_corruption()
-> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let shard1 = dir.path().join("model-00001-of-00002.gguf");
    let shard2 = dir.path().join("model-00002-of-00002.gguf");

    let cols = 512_u32;
    let rows = 256_u32;
    let n_expert = 6_u32;

    let spine_data = vec![0x3c_u8; 256 * 2]; // 256 BF16 elements

    let l3_gate = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, n_expert, 1)?;
    let l3_up = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, n_expert, 2)?;
    let l3_down = make_trellis_tensor_bytes(QuantType::Iq4Kt, rows, cols, n_expert, 3)?;

    let l4_gate = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, n_expert, 6)?;
    let l4_up = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, n_expert, 4)?;
    let l4_down = make_trellis_tensor_bytes(QuantType::Iq4Kt, rows, cols, n_expert, 5)?;

    write_synthetic_gguf(
        &shard1,
        Some("glm5next"),
        &[
            TensorDef {
                name: "token_embd.weight",
                dims: &[256],
                quant: QuantType::Bf16,
                data: spine_data,
            },
            TensorDef {
                name: "blk.3.ffn_gate_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(n_expert)],
                quant: QuantType::Iq3Kt,
                data: l3_gate,
            },
            TensorDef {
                name: "blk.3.ffn_up_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(n_expert)],
                quant: QuantType::Iq3Kt,
                data: l3_up,
            },
            TensorDef {
                name: "blk.3.ffn_down_exps.weight",
                dims: &[u64::from(rows), u64::from(cols), u64::from(n_expert)],
                quant: QuantType::Iq4Kt,
                data: l3_down,
            },
        ],
    )?;

    write_synthetic_gguf(
        &shard2,
        None,
        &[
            TensorDef {
                name: "blk.4.ffn_gate_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(n_expert)],
                quant: QuantType::Iq3Kt,
                data: l4_gate,
            },
            TensorDef {
                name: "blk.4.ffn_up_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(n_expert)],
                quant: QuantType::Iq3Kt,
                data: l4_up,
            },
            TensorDef {
                name: "blk.4.ffn_down_exps.weight",
                dims: &[u64::from(rows), u64::from(cols), u64::from(n_expert)],
                quant: QuantType::Iq4Kt,
                data: l4_down,
            },
        ],
    )?;

    let trace1 = dir.path().join("route1.trace");
    write_routing_trace(&trace1, &[3, 4], &[(3, 4, 80), (4, 5, 60), (3, 2, 10)])?;
    let trace2 = dir.path().join("route2.trace");
    write_routing_trace(&trace2, &[3, 4], &[(4, 1, 90), (3, 0, 40)])?;

    let k3obj_path = dir.path().join("model.k3obj");
    let pack = pack_gguf_to_k3obj(&shard1, &k3obj_path, Some(&trace1))?;
    assert_eq!(pack.arch_id, "glm5next");
    assert_eq!(pack.n_layers, 2);
    assert_eq!(pack.n_expert, n_expert);
    assert_eq!(pack.spine_bytes, 512);
    assert!(pack.has_trace);
    assert_eq!(pack.decode_trace_selections, 150);

    let rates = HardwareRates {
        device_bus_gb_s: 120.0,
        host_seq_gb_s: 64.0,
        host_gather_gb_s: 28.0,
        nvme_rand_gb_s: 3.0,
        iq3_single_gb_s: 2.0,
        iq3_all_gb_s: 8.0,
        iq4_single_gb_s: 2.5,
        iq4_all_gb_s: 9.0,
    };
    let workers = vec![
        WorkerSpec::new("worker-a", "127.0.0.1:9101", 400_000, 50_000)?,
        WorkerSpec::new("worker-b", "127.0.0.1:9102", 400_000, 100_000)?,
    ];
    let cache_dir = dir.path().join("cache");
    let sym_path = dir.path().join("current.k3lnk");

    let outcome1 = link_k3obj_to_k3lnk(
        &k3obj_path,
        &LinkRequest {
            cache_dir: &cache_dir,
            kernel_layout: KernelLayout::Ymm256,
            budgets: TierBudgets {
                device_bytes: 360_000,
                host_bytes: 700_000,
            },
            workers: &workers,
            rates: &rates,
            trace_path: None,
            allow_widen: true,
            nvme_direct_io: true,
            emit_f53q: true,
            emit_worker_bins: true,
            mirror: WorkerMirrorConfig::default(),
            symlink: Some(&sym_path),
            force: false,
        },
    )?;

    let s1 = match &outcome1 {
        wl_formats::LinkOutcome::Linked(s) => s,
        wl_formats::LinkOutcome::CacheHit(_) => {
            return Err("expected cold link on first run".into());
        }
    };
    assert!(s1.device_records > 0);
    assert!(s1.host_records > 0);
    assert!(s1.remote_records > 0);
    assert!(s1.nvme_records > 0);
    assert_eq!(
        s1.device_records + s1.host_records + s1.remote_records + s1.nvme_records,
        12
    );
    assert_eq!(s1.worker_bundles.len(), 2);
    assert!(Path::new(&s1.k3lnk_path).is_file());
    assert!(sym_path.is_file());

    for b in &s1.worker_bundles {
        assert!(Path::new(&b.set_path).is_file());
        assert!(Path::new(&b.idx_path).is_file());
        if let Some(ref bp) = b.bin_path {
            assert_eq!(fs::metadata(bp)?.len(), b.slab_bytes);
        }
    }

    // Minor probe jitter with same trace hits cache cleanly.
    let mut jitter_rates = rates.clone();
    jitter_rates.host_seq_gb_s *= 1.01;
    jitter_rates.iq3_all_gb_s *= 0.99;
    let outcome2 = link_k3obj_to_k3lnk(
        &k3obj_path,
        &LinkRequest {
            cache_dir: &cache_dir,
            kernel_layout: KernelLayout::Ymm256,
            budgets: TierBudgets {
                device_bytes: 360_000,
                host_bytes: 700_000,
            },
            workers: &workers,
            rates: &jitter_rates,
            trace_path: None,
            allow_widen: true,
            nvme_direct_io: true,
            emit_f53q: false,
            emit_worker_bins: false,
            mirror: WorkerMirrorConfig::default(),
            symlink: None,
            force: false,
        },
    )?;
    assert!(matches!(outcome2, wl_formats::LinkOutcome::CacheHit(_)));

    // Passing a changed --trace MUST invalidate link_key and produce a fresh LinkOutcome::Linked!
    let outcome3 = link_k3obj_to_k3lnk(
        &k3obj_path,
        &LinkRequest {
            cache_dir: &cache_dir,
            kernel_layout: KernelLayout::Ymm256,
            budgets: TierBudgets {
                device_bytes: 360_000,
                host_bytes: 700_000,
            },
            workers: &workers,
            rates: &rates,
            trace_path: Some(&trace2),
            allow_widen: true,
            nvme_direct_io: true,
            emit_f53q: false,
            emit_worker_bins: false,
            mirror: WorkerMirrorConfig::default(),
            symlink: None,
            force: false,
        },
    )?;
    let s3 = match &outcome3 {
        wl_formats::LinkOutcome::Linked(s) => s,
        wl_formats::LinkOutcome::CacheHit(_) => {
            return Err("changed --trace must invalidate cached .k3lnk".into());
        }
    };
    assert_ne!(s3.link_key, s1.link_key);

    // Verify spot & full sweep
    let lnk_path = Path::new(&s1.k3lnk_path);
    let spot: VerifyReport = verify_k3lnk(lnk_path, false)?;
    assert_eq!(spot.experts_checked, 12);
    let full: VerifyReport = verify_k3lnk(lnk_path, true)?;
    assert_eq!(full.experts_checked, 12);

    // Check NVMe alignment + verify single byte flip breaks verification
    let opened = K3LnkFile::open(lnk_path)?;
    for r in opened.residents() {
        if r.tier == TierKind::LocalNvme {
            assert_eq!(r.file_offset % 4096, 0);
        }
    }

    let r0 = opened.residents()[0];
    let spec0 = &opened.layers()[usize::from(r0.layer_ord)];
    let mut corrupt = fs::read(lnk_path)?;
    let anchor = anchor_row(spec0.layer_id(), u32::from(r0.expert), spec0.ffn_rows()) as u64;
    let up_row_bytes =
        wl_trellis::target_row_bytes(spec0.up_type(), spec0.hidden_cols(), r0.layout)? as u64;
    let g_len = spec0.matrix_layout_bytes(wl_core::MatrixRole::Gate, r0.layout)?;
    let flip_pos = (r0.file_offset + g_len + anchor * up_row_bytes + 8) as usize;
    corrupt[flip_pos] ^= 0x80;
    let corrupt_path = dir.path().join("corrupt.k3lnk");
    fs::write(&corrupt_path, corrupt)?;

    let err_spot = verify_k3lnk(&corrupt_path, false);
    assert!(matches!(
        err_spot,
        Err(FormatError::IntegrityMismatch { .. })
    ));
    let err_full = verify_k3lnk(&corrupt_path, true);
    assert!(matches!(
        err_full,
        Err(FormatError::IntegrityMismatch { .. })
    ));

    let _ = (
        File::open(lnk_path)?,
        hash_row_in_layout as fn(_, _, _, _, _) -> _,
    );
    Ok(())
}

#[test]
fn gateless_moe_links_and_verifies_while_rejecting_f53q_export() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let gguf = dir.path().join("ergo.gguf");
    let k3obj = dir.path().join("ergo.k3obj");
    let cache = dir.path().join("cache");

    let cols = 256_u32;
    let rows = 256_u32;
    let nx = 2_u32;
    let up = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, nx, 11)?;
    let down = make_trellis_tensor_bytes(QuantType::Iq4Kt, rows, cols, nx, 12)?;

    write_synthetic_gguf(
        &gguf,
        Some("ergo"),
        &[
            TensorDef {
                name: "blk.0.ffn_up_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(nx)],
                quant: QuantType::Iq3Kt,
                data: up,
            },
            TensorDef {
                name: "blk.0.ffn_down_exps.weight",
                dims: &[u64::from(rows), u64::from(cols), u64::from(nx)],
                quant: QuantType::Iq4Kt,
                data: down,
            },
        ],
    )?;

    pack_gguf_to_k3obj(&gguf, &k3obj, None)?;
    let rates = HardwareRates {
        device_bus_gb_s: 0.0,
        host_seq_gb_s: 50.0,
        host_gather_gb_s: 20.0,
        nvme_rand_gb_s: 3.0,
        iq3_single_gb_s: 2.0,
        iq3_all_gb_s: 8.0,
        iq4_single_gb_s: 2.5,
        iq4_all_gb_s: 9.0,
    };

    let ok_res = link_k3obj_to_k3lnk(
        &k3obj,
        &LinkRequest {
            cache_dir: &cache,
            kernel_layout: KernelLayout::Warp32,
            budgets: TierBudgets {
                device_bytes: 0,
                host_bytes: 512 * 1024,
            },
            workers: &[],
            rates: &rates,
            trace_path: None,
            allow_widen: false,
            nvme_direct_io: false,
            emit_f53q: false,
            emit_worker_bins: false,
            mirror: WorkerMirrorConfig::default(),
            symlink: None,
            force: false,
        },
    )?;
    verify_k3lnk(Path::new(&ok_res.summary().k3lnk_path), true)?;

    // Assigning a gateless expert to an f53q worker with --emit-f53q must fail cleanly.
    let workers = vec![WorkerSpec::new("w0", "127.0.0.1:9105", 10_000_000, 50_000)?];
    let bad = link_k3obj_to_k3lnk(
        &k3obj,
        &LinkRequest {
            cache_dir: &cache,
            kernel_layout: KernelLayout::Canonical,
            budgets: TierBudgets::default(),
            workers: &workers,
            rates: &rates,
            trace_path: None,
            allow_widen: false,
            nvme_direct_io: false,
            emit_f53q: true,
            emit_worker_bins: false,
            mirror: WorkerMirrorConfig::default(),
            symlink: None,
            force: false,
        },
    );
    assert!(matches!(bad, Err(FormatError::InvalidFormat(_))));
    Ok(())
}

#[test]
fn mirror_workers_and_host_spill_emit_overlapping_sequential_bundles() -> Result<(), Box<dyn Error>>
{
    let dir = tempfile::tempdir()?;
    let gguf = dir.path().join("moe.gguf");
    let cols = 512_u32;
    let rows = 256_u32;
    let n_expert = 6_u32;

    let spine = vec![0x3c_u8; 256 * 2];
    let l3_gate = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, n_expert, 1)?;
    let l3_up = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, n_expert, 2)?;
    let l3_down = make_trellis_tensor_bytes(QuantType::Iq4Kt, rows, cols, n_expert, 3)?;
    let l4_gate = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, n_expert, 4)?;
    let l4_up = make_trellis_tensor_bytes(QuantType::Iq3Kt, cols, rows, n_expert, 5)?;
    let l4_down = make_trellis_tensor_bytes(QuantType::Iq4Kt, rows, cols, n_expert, 6)?;

    write_synthetic_gguf(
        &gguf,
        Some("glm5next"),
        &[
            TensorDef {
                name: "token_embd.weight",
                dims: &[256],
                quant: QuantType::Bf16,
                data: spine,
            },
            TensorDef {
                name: "blk.3.ffn_gate_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(n_expert)],
                quant: QuantType::Iq3Kt,
                data: l3_gate,
            },
            TensorDef {
                name: "blk.3.ffn_up_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(n_expert)],
                quant: QuantType::Iq3Kt,
                data: l3_up,
            },
            TensorDef {
                name: "blk.3.ffn_down_exps.weight",
                dims: &[u64::from(rows), u64::from(cols), u64::from(n_expert)],
                quant: QuantType::Iq4Kt,
                data: l3_down,
            },
            TensorDef {
                name: "blk.4.ffn_gate_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(n_expert)],
                quant: QuantType::Iq3Kt,
                data: l4_gate,
            },
            TensorDef {
                name: "blk.4.ffn_up_exps.weight",
                dims: &[u64::from(cols), u64::from(rows), u64::from(n_expert)],
                quant: QuantType::Iq3Kt,
                data: l4_up,
            },
            TensorDef {
                name: "blk.4.ffn_down_exps.weight",
                dims: &[u64::from(rows), u64::from(cols), u64::from(n_expert)],
                quant: QuantType::Iq4Kt,
                data: l4_down,
            },
        ],
    )?;

    let k3obj = dir.path().join("moe.k3obj");
    pack_gguf_to_k3obj(&gguf, &k3obj, None)?;

    let rates = HardwareRates {
        device_bus_gb_s: 120.0,
        host_seq_gb_s: 64.0,
        host_gather_gb_s: 28.0,
        nvme_rand_gb_s: 3.0,
        iq3_single_gb_s: 2.0,
        iq3_all_gb_s: 8.0,
        iq4_single_gb_s: 2.5,
        iq4_all_gb_s: 9.0,
    };
    let worker_ram_bytes = 2_200_000_u64;
    let workers = vec![
        WorkerSpec::new("worker-a", "127.0.0.1:9121", worker_ram_bytes, 50_000)?,
        WorkerSpec::new("worker-b", "127.0.0.1:9122", worker_ram_bytes, 100_000)?,
    ];
    let cache_dir = dir.path().join("cache");

    // Mirroring/spill with sequential .idx offsets must reject emit_worker_bins=false.
    let bad = link_k3obj_to_k3lnk(
        &k3obj,
        &LinkRequest {
            cache_dir: &cache_dir,
            kernel_layout: KernelLayout::Canonical,
            budgets: TierBudgets {
                device_bytes: 0,
                host_bytes: 700_000,
            },
            workers: &workers,
            rates: &rates,
            trace_path: None,
            allow_widen: false,
            nvme_direct_io: false,
            emit_f53q: true,
            emit_worker_bins: false,
            mirror: WorkerMirrorConfig {
                mirror_workers: true,
                host_spill_bytes: 0,
            },
            symlink: None,
            force: false,
        },
    );
    assert!(matches!(bad, Err(FormatError::InvalidFormat(_))));
    assert!(
        !cache_dir.exists(),
        "rejected request must not create .k3lnk or cache dir"
    );

    // Clean link on the same key with mirror_workers=true + host_spill_bytes=800_000.
    let out = link_k3obj_to_k3lnk(
        &k3obj,
        &LinkRequest {
            cache_dir: &cache_dir,
            kernel_layout: KernelLayout::Canonical,
            budgets: TierBudgets {
                device_bytes: 0,
                host_bytes: 700_000,
            },
            workers: &workers,
            rates: &rates,
            trace_path: None,
            allow_widen: false,
            nvme_direct_io: false,
            emit_f53q: true,
            emit_worker_bins: true,
            mirror: WorkerMirrorConfig {
                mirror_workers: true,
                host_spill_bytes: 800_000,
            },
            symlink: None,
            force: false,
        },
    )?;

    let s = out.summary();
    assert!(s.host_records > 0);
    assert!(s.remote_records > 0);
    assert_eq!(s.worker_bundles.len(), 2);

    let total_spilled: u32 = s.worker_bundles.iter().map(|b| b.host_spill_records).sum();
    assert!(total_spilled > 0);

    let lnk = K3LnkFile::open(Path::new(&s.k3lnk_path))?;
    let lnk_bytes = fs::read(&s.k3lnk_path)?;
    let layers = lnk.layers();
    let residents = lnk.residents();

    let mut per_worker_sets: Vec<BTreeSet<(u32, u16)>> = Vec::with_capacity(2);
    for b in &s.worker_bundles {
        assert!(b.primary_records > 0);
        assert!(b.mirrored_records > 0);
        assert_eq!(
            b.record_count,
            b.primary_records + b.mirrored_records + b.host_spill_records
        );
        assert!(b.slab_bytes <= worker_ram_bytes);

        let bin_path = b.bin_path.as_deref().ok_or("missing worker .bin path")?;
        let bin_bytes = fs::read(bin_path)?;
        assert_eq!(bin_bytes.len() as u64, b.slab_bytes);

        let set_text = fs::read_to_string(&b.set_path)?;
        let idx_text = fs::read_to_string(&b.idx_path)?;
        let set_lines: Vec<&str> = set_text.lines().collect();
        let idx_lines: Vec<&str> = idx_text.lines().collect();
        assert_eq!(set_lines.len(), b.record_count as usize);
        assert_eq!(idx_lines.len(), b.record_count as usize);

        let mut seen = BTreeSet::new();
        let mut prev_pair: Option<(u32, u16)> = None;
        let mut expected_off = 0u64;

        for (sl, il) in set_lines.iter().zip(idx_lines.iter()) {
            let mut sp = sl.split_whitespace();
            let lid: u32 = sp.next().ok_or("missing lid")?.parse()?;
            let ex: u16 = sp.next().ok_or("missing ex")?.parse()?;
            assert!(sp.next().is_none());
            assert!(seen.insert((lid, ex)), "duplicate ({lid}, {ex}) in worker");
            if let Some(prev) = prev_pair {
                assert!(prev < (lid, ex), "unsorted ({lid}, {ex}) after {prev:?}");
            }
            prev_pair = Some((lid, ex));

            let mut ip = il.split_whitespace();
            let gid: u64 = ip.next().ok_or("missing gid")?.parse()?;
            let off: u64 = ip.next().ok_or("missing off")?.parse()?;
            let _gate_ty: u32 = ip.next().ok_or("missing gate_ty")?.parse()?;
            let _down_ty: u32 = ip.next().ok_or("missing down_ty")?.parse()?;
            assert!(ip.next().is_none());
            assert_eq!(gid, u64::from(lid) * u64::from(n_expert) + u64::from(ex));
            assert_eq!(off, expected_off, "non-sequential offset for ({lid}, {ex})");

            let res = residents
                .iter()
                .find(|r| layers[usize::from(r.layer_ord)].layer_id() == lid && r.expert == ex)
                .ok_or("resident missing in .k3lnk")?;
            let rlen = res.record_len as usize;
            let loff = res.file_offset as usize;
            assert_eq!(
                &bin_bytes[off as usize..off as usize + rlen],
                &lnk_bytes[loff..loff + rlen],
                "worker .bin slice mismatch for ({lid}, {ex})"
            );
            expected_off += res.record_len;
        }
        assert_eq!(expected_off, b.slab_bytes);
        per_worker_sets.push(seen);
    }

    assert!(
        per_worker_sets[0].intersection(&per_worker_sets[1]).count() > 0,
        "expected overlapping mirrored pairs across worker-a and worker-b"
    );

    // Mirroring with host_spill_bytes=0 must mirror ONLY primary RemoteWorker experts (no HostBank experts).
    let mirror_only = link_k3obj_to_k3lnk(
        &k3obj,
        &LinkRequest {
            cache_dir: &cache_dir,
            kernel_layout: KernelLayout::Canonical,
            budgets: TierBudgets {
                device_bytes: 0,
                host_bytes: 700_000,
            },
            workers: &workers,
            rates: &rates,
            trace_path: None,
            allow_widen: false,
            nvme_direct_io: false,
            emit_f53q: true,
            emit_worker_bins: true,
            mirror: WorkerMirrorConfig {
                mirror_workers: true,
                host_spill_bytes: 0,
            },
            symlink: None,
            force: false,
        },
    )?;
    for b in &mirror_only.summary().worker_bundles {
        assert_eq!(b.host_spill_records, 0);
        let set_text = fs::read_to_string(&b.set_path)?;
        for sl in set_text.lines() {
            let mut sp = sl.split_whitespace();
            let lid: u32 = sp.next().ok_or("missing lid")?.parse()?;
            let ex: u16 = sp.next().ok_or("missing ex")?.parse()?;
            let res = residents
                .iter()
                .find(|r| layers[usize::from(r.layer_ord)].layer_id() == lid && r.expert == ex)
                .ok_or("resident missing")?;
            assert_eq!(res.tier, TierKind::RemoteWorker);
        }
    }

    // Re-linking on the SAME cache_dir without mirroring emits isolated `<key>.workers/` and removes stale `.bin` when emit_worker_bins=false.
    let unmirrored_with_bin = link_k3obj_to_k3lnk(
        &k3obj,
        &LinkRequest {
            cache_dir: &cache_dir,
            kernel_layout: KernelLayout::Canonical,
            budgets: TierBudgets {
                device_bytes: 0,
                host_bytes: 700_000,
            },
            workers: &workers,
            rates: &rates,
            trace_path: None,
            allow_widen: false,
            nvme_direct_io: false,
            emit_f53q: true,
            emit_worker_bins: true,
            mirror: WorkerMirrorConfig::default(),
            symlink: None,
            force: false,
        },
    )?;
    for (bm, bu) in s
        .worker_bundles
        .iter()
        .zip(unmirrored_with_bin.summary().worker_bundles.iter())
    {
        assert_ne!(bm.set_path, bu.set_path);
        assert!(Path::new(bu.bin_path.as_deref().ok_or("expected bin")?).is_file());
        assert_eq!(bu.mirrored_records, 0);
        assert_eq!(bu.host_spill_records, 0);
        assert_eq!(bu.record_count, bu.primary_records);
    }

    let unmirrored_no_bin = link_k3obj_to_k3lnk(
        &k3obj,
        &LinkRequest {
            cache_dir: &cache_dir,
            kernel_layout: KernelLayout::Canonical,
            budgets: TierBudgets {
                device_bytes: 0,
                host_bytes: 700_000,
            },
            workers: &workers,
            rates: &rates,
            trace_path: None,
            allow_widen: false,
            nvme_direct_io: false,
            emit_f53q: true,
            emit_worker_bins: false,
            mirror: WorkerMirrorConfig::default(),
            symlink: None,
            force: false,
        },
    )?;
    for bu in &unmirrored_no_bin.summary().worker_bundles {
        assert!(bu.bin_path.is_none());
        let stale_bin = Path::new(&bu.set_path).with_extension("bin");
        assert!(!stale_bin.exists(), "stale .bin should be removed");
    }
    Ok(())
}
