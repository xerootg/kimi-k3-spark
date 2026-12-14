# `weight-link` Architecture (Pass B Standalone Linker)

`weight-link` implements Pass B (and a lightweight Pass A canonical `.k3obj` packer from GGUF shards) for the two-pass weight compiler documented in [`../../docs/WEIGHT_COMPILER.md`](../../docs/WEIGHT_COMPILER.md).

## Crate Dependency Graph

```text
                  ┌───────────────┐
                  │    wl-core    │  QuantType, LayerSpec, placement, widen rule,
                  │  (zero deps)  │  5% probe bucketing (zero serde, I/O, unsafe)
                  └───────┬───────┘
                          ▼
                  ┌───────────────┐
                  │  wl-trellis   │  Safe C FFI over tools/glm53/kt_trellis.h,
                  │ (+ C99 bridge)│  per-layout lossless transforms & FNV-1a-64
                  └───────┬───────┘
                          ▼
                  ┌───────────────┐
                  │  wl-formats   │  GGUF, trace, .k3obj, .k3lnk, f53q,
                  │ (serde + I/O) │  atomic probe snapshot cache
                  └───────┬───────┘
                          ▼
                  ┌───────────────┐
                  │   wl-probe    │  RAM/NVMe/trellis decode probe,
                  │  (zero serde) │  worker RTT, host fingerprint
                  └───────┬───────┘
                          ▼
                  ┌───────────────┐
                  │    wl-cli     │  Binary `weight-link`:
                  │ (weight-link) │  pack, probe, link, verify, inspect
                  └───────────────┘
```

## Binary Store Formats

### 1. Canonical Object Store (`.k3obj`)

Portable Pass A output independent of any box:

| Region | Offset / Size | Contents |
|---|---|---|
| Header | `0..192` (`192` B) | Magic `K3OBJ\0\x01\0`, `arch_id[32]`, `n_layers`, `n_expert`, table offsets, `spine_bytes`, `manifest_hash[32]`, `has_trace` |
| Layer Table | `n_layers * 80` B | `layer_id`, `gate_type` (`u32::MAX` = absent), `up_type`, `down_type`, `hidden_cols`, `ffn_rows`, `gate_bytes`, `up_bytes`, `down_bytes`, `canonical_record_bytes`, `widened_record_bytes`, `record_offset` (base per layer) |
| Digest Table | `n_layers * n_expert * 48` B | `ExpertDigest`: full (`gate`, `up`, `down`) and deterministic `anchor_row` FNV-1a-64 digests computed through `kt_trellis.h` |
| Trace Table | optional `n_layers * n_expert * 8` B | `u64` decode selection counts imported from a binary routing trace |
| Record Arena | `64`-B aligned base, unpadded stride | Contiguous `gate \| up \| down` records per `(layer_ord, expert)` with zero inter-record padding |

`manifest_hash` is the `blake3` hash over `(arch_id, n_layers, n_expert, LayerSpec[], ExpertDigest[])`.

### 2. Linked Target Store (`.k3lnk`)

Target-relocated Pass B output, cached by `link_key`:

```text
link_key = blake3(
    "K3LNK-v1" || manifest_hash || trace_hash || bucketed_rates (5% bands) ||
    tier_budgets || worker_descriptors || kernel_layout_abi ||
    allow_widen || nvme_direct_io
)
```

| Region | Alignment / Size | Contents |
|---|---|---|
| Header | `192` B | Magic `K3LNK\0\x01\0`, `link_key[32]`, `manifest_hash[32]`, `kernel_layout`, start offsets for `DeviceBank`, `HostBank`, `RemoteWorker`, `LocalNvme`, `total_file_bytes` |
| Layer Table | `n_layers * 80` B | Copied canonical geometry and widened record sizing |
| Worker Table | `n_workers * 128` B | Worker `name[32]`, `endpoint[64]`, RAM budget, `us_per_pair_x100`, `record_count`, `slab_offset_in_file` |
| Resident Index | `n_layers * n_expert * 32` B | Static `(tier, worker_index, layout_tag, arena_offset, record_len)` lookup table for O(1) runtime dispatch |
| Digest Table | `n_layers * n_expert * 48` B | Pass A reference digests preserved verbatim |
| Tier Arenas | Variable | `DeviceBank` (64-B base, unpadded), `HostBank` (4096-B base, unpadded), `RemoteWorker` contiguous canonical slabs (4096-B aligned per worker), `LocalNvme` (4096-B aligned per record when `--nvme-direct-io`, else unpadded) |

## Layout Permutations & Exactness Contract

- **`Canonical` (`0`):** Identical byte layout to GGUF (`[f32 row_d][superblocks]`). Remote `f53q` worker slabs always emit `Canonical` so existing `f53q` binaries serve them unchanged.
- **`SimdYmm256` (`1`) & `Warp32` (`2`):** Lossless superblock stream reorganizations grouping `[f32 row_d]`, sub-block headers, `ql`, and `qh` across superblocks for coalesced lane reads without changing a single weight value.
- **`WidenedInt8` (`3`):** Pre-decoded trellis row `[f32 row_d][i8 sub_scales[ncols/32]][i8 weights[ncols]]` emitted in local RAM/device tiers **only** when both widen gates pass (`coder_decode_gb_s < 0.85 * tier_bus_gb_s` and projected net throughput gain `>= 3%`).
- Every record written into `.k3lnk` is re-hashed in its actual written layout through `wl-trellis` (`kt_trellis.h`) and compared against `ExpertDigest` before `fsync` + atomic rename commits the file. Warm boots validate header magic, `link_key`, exact file length, and a deterministic SplitMix64 sample of 64 experts (3 anchor rows each) in `< 1 ms`.
