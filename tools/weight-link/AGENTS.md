# Agent & Engineering Guidelines

Read [`ARCHITECTURE.md`](ARCHITECTURE.md) and this file before designing, editing, or reviewing code in this workspace.

## 1. Core Engineering Philosophy

- **Zero legacy shims:** Never add backwards-compatibility shims, schema converters, transitional adapters, or dead-code fallbacks. When an interface or binary layout changes, update every producer, consumer, test, and document together.
- **Code describes the present:** Never name files, types, tests, fixtures, comments, or strings after prior audits, waves, tracks, sprints, phases, milestones (`Phase*`, `M1`/`M2`, `v2`/`v3`), `"smell"`/`"followup"`/`"regression"` grab-bags, or historical lore. Describe current domain concepts and invariants directly.
- **Compile-time encapsulation, SPOT & DRY:** Enforce subsystem firewalls via types, private fields, parse-don't-validate constructors, exhaustive `match`es, and Cargo dependency boundaries. Put transitions behind owner methods rather than mutable public bags or `pub(crate)` bypasses.
- **No source-scanner tests:** Never write, add, or retain a test, script, or CI check that greps, tokenizes, or parses source files to police architecture or duplication. Enforce invariants in owning types and test observable behavior through real interfaces.
- **Self-contained tests:** Build all fixtures inside tests using `tempfile::tempdir()` or deterministic in-memory inputs. Never depend on local model checkpoints or private host paths in `cargo test`.
- **Public privacy discipline:** Never commit LAN/WAN IP addresses, hostnames, home/server paths, credentials, network topologies, or private hardware identifiers. Refer to targets generically by capability.
- **Hot-path safety:** Zero `.unwrap()`, `.expect()`, `panic!`, `todo!`, `unimplemented!`, or `dbg!` anywhere in library or test code; keep inner hashing and layout loops allocation-free and lock-free, and heap-allocate large probe buffers so debug-mode tests never overflow stacks.

## 2. Crate Firewalls (`Cargo.toml` Enforced)

1. **`crates/wl-core`:** Pure domain types (`QuantType`, `LayerSpec`, `ExpertDigest`, `HardwareRates`, `BucketedRates`, `TierKind`, `LayoutTag`, `PlacementPlan`, `WidenDecision`), placement and two-gate widen math. **Zero external dependencies, zero `serde`, zero file/network I/O, zero `unsafe`.**
2. **`crates/wl-trellis`:** Safe FFI wrapper over `tools/glm53/kt_trellis.h`, exact canonical FNV-1a-64 row digesting, lossless SIMD/warp superblock reorganization, and widened `int8` decode/hash verification. Depends only on `wl-core` (+ `cc` build dependency). No file or network I/O.
3. **`crates/wl-formats`:** Bounded GGUF shard reader, binary routing-trace parser, `.k3obj` canonical store codec, `.k3lnk` atomic linker/cache manager, 64-expert `< 1 ms` spot check & `--verify-store` full sweep, and `f53q` worker bundle exporter. Owns all binary codecs, persistent `serde` DTOs (including probe snapshot caching), `blake3` link-key hashing, and filesystem persistence.
4. **`crates/wl-probe`:** Bounded startup hardware probe measuring host RAM sequential/gather bandwidth, NVMe random-record read rate, single-core and multi-core `IQ3_KT`/`IQ4_KT` decode throughput via `wl-trellis`, optional TCP worker RTT, and host fingerprint caching via `wl-formats`. Zero `serde`.
5. **`crates/wl-cli` (`weight-link` binary):** Argument parsing, subcommands (`pack`, `probe`, `link`, `verify`, `inspect`), `--json`/human reporting, and atomic symlink updates.

## 3. Code Smell Radar

Hunt and eliminate structural smells as you work, and report any out-of-scope observations with `file:line` references in `### Smells / Follow-ups Spotted`:

1. Duplicated block/row size math outside `wl-core`.
2. Unchecked integer casts (`u64 -> usize` or `usize -> u32`) or unbounded allocations driven by untrusted header fields.
3. Partial error handling, non-atomic `.k3lnk` commits, or unverified target layouts bypassing `wl-trellis` digest checks.
4. Leaky representations or `match` arms that drift across `QuantType` or `LayoutTag` variants.

## 4. Verification Gates

Run all five commands from `tools/weight-link` after the final edit:

1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo clippy --no-default-features --all-targets -- -D warnings`
4. `cargo test --workspace`
5. `cargo test --workspace --release`
