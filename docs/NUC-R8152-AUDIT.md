# NUC USB 10GbE audit: r8152 2.22.1, the onboard 2.5GbE, and the switch path

Date: Tuesday 2026-12-01 (evening, Pacific). Boxes: the Spark (192.168.4.209, client) and nuc2 (192.168.4.249,
server). nuc1 was not touched. Raw logs: `docs/evidence/glm-windows-2026-10-30/tp/rtt/audit/`. Patches and the
build/install notes: `tools/r8152-audit/patches/`. Driver source copy (GPL-2.0-only, read-only reference):
`tools/r8152-audit/src/`; mainline `r8152.c` (v6.8 and current master) for comparison: `tools/r8152-audit/mainline/`.

## Summary

- **The USB 10G stays the better link.** Best 16 KiB round trip (TCP, spin, IMOD 0, rx-usecs 5, Spark flow hashed onto
  its mlx5 port): **81-84 us p50**, about 150 p90, 180-214 p99. The onboard 2.5G at its best: **166-168 us p50**,
  173-182 p90, 190-201 p99. Per token (140 waits) that is about **11.5 ms against 23.4 ms**. The gap is almost exactly the
  wire time of 16 KiB at 2.5 versus 10 Gb/s.
- **No driver patch is worth loading for latency.** bpftrace on the live driver shows the TX tasklet hop is about
  0.7 us median and 2.0 us mean (keyed by tasklet; probe overhead included), so inlining `tx_bottom` (B1) saves
  under 1 us at p50 and at most about 2 us on average. RX and TX are already zero-copy (page frags and
  scatter-gather), so B4 was already done. B2 cannot help one 16 KiB message. The biggest software cost on nuc2 TX is
  `usb_submit_urb` at 2-4 us per URB (xHCI plus IOMMU mapping), which is not driver code.
  One driver-side candidate remains: about one order-4 (64 KiB) RX buffer allocation per round trip inside the NAPI
  poll (A14). Patch 0004 lets that be A/B tested live after one module load; it is not measured.
- **Real bugs:** BQL accounting has races between the URB-completion path and the tx-tasklet error paths, and between
  the tasklet and `ndo_start_xmit`. `tx_dropped` is counted twice when a TX URB fails. Patches written and
  compile-tested, not loaded.
- **Track C:** EEE is not active on any hop; nothing to gain there. No pause frames were sent or received on any port.
  Jumbo frames are blocked by the Spark's MTU 1500, which this audit was not allowed to change. **The one real
  link-level lever:** which Spark bond slave carries the flow. With the flow on mlx5 (DAC) the 16 KiB TCP round trip is
  82 us p50. With the flow on r8127 (10GBASE-T) it is 98 us, and UDP gets 40 us worse.
- **Context correction:** the switch on the 10G path is **not** the Omada. The Spark and the nuc2 USB 10G both
  connect to an **IBM/Lenovo RackSwitch G8124-E** (LLDP from the Spark; nuc2's netplan comment agrees: "G8124-E blade
  port 12, VLAN 3"). The G8124-E is a cut-through switch, about 570 ns port to port. The Omada root switch is
  only on the 2.5G path (nuc2 `enp86s0`), and frames from it reach the Spark through an uplink to the G8124-E.
- **Left changed on nuc2: nothing.** Every knob was put back and checked; details at the end. One build directory
  was added: `~/kf/r8152-audit-build`.

## Blocker for track A step 4

nuc2's USB 10G (`enx34c8d6b3077e`, RTL8159, r8152 2.22.1) is the **primary slave of `bond0`** (active-backup,
`primary usb10g`, `primary_reselect always`). `bond0` carries the node IP 192.168.4.249, the default route and
flannel. The audit rule says not to unload the module live when the 10G is the cluster interface, so no patched
module was loaded. A reload would drop the slave from the bond, fail over to `enp86s0`, and depend on netplan putting
the re-created interface back into the bond. The patches were compile-tested on nuc2 instead (clean build against
6.8.0-149-generic). For B1, the hop it would remove was measured directly with bpftrace. If you want an on-hardware
A/B later, `tools/r8152-audit/patches/README.md` has the exact move-bond, swap and restore sequence.

## Corrections to `rtt/NOTES-nuc-usb-driver.txt`

Reading the code changed four statements in the earlier notes:

1. **RX is not one copy per frame.** `rx_copybreak` is 256 B (`ethtool --get-tunable ... rx-copybreak`). Any frame
   longer than that is attached as a page fragment of the URB buffer (`skb_add_rx_frag` + `napi_gro_frags`,
   `r8152.c:3760-3790`). Only the first 256 B is copied, and only when the NAPI budget is exhausted. B4 is already in the
   driver.
2. **TX is not `skb_copy_bits` here.** `sg_use` is on (the xHCI has no SG constraint; `gso_max_size 32768`,
   `tso_max_segs 18` confirm it), so `r8152_tx_agg_sg_fill` (`r8152.c:3360`) pushes the TX descriptor into the skb
   headroom and hands the skb's own pages to the URB as a scatterlist. Zero-copy.
3. **The RTL8159 RX buffer is 48 KiB, not 32 KiB** (`r8152.c:33379`, `RTL_VER_17_*`). `USB_RX_EARLY_SIZE` is therefore
   about 46 KiB / 16.
4. The DKMS source directory is `/usr/src/realtek-r8152-2.22.1` (the package is `realtek-r8152`).

## Track A: findings

Line numbers are in `tools/r8152-audit/src/src/r8152.c` (unpatched).

| # | file:line | kind | finding | status |
|---|---|---|---|---|
| A1 | 2814 (`r8152_csum_workaround`) vs 4183 (`rtl8152_start_xmit`) | correctness | `netdev_sent_queue()` (BQL `dql_queued`) is called from the TX tasklet without the tx queue lock, while `ndo_start_xmit` calls it under that lock on another CPU. `dql_queued` is not atomic: `num_queued` can lose an update. The result is a skewed BQL limit or, if completions overtake, the `BUG_ON` in `dql_completed`. Rare: only skbs whose transport offset is past the hardware limit (long IPv6 extension chains, some tunnels). | patch 0001 (compile-tested) |
| A2 | 2440, 2502 (URB callbacks) vs 2819, 2830, 3163, 3220, 3400, 3428, 3503 (tasklet error paths) | correctness | `netdev_completed_queue()` runs from the HCD giveback context and, on drop or error paths, from the tasklet on a different CPU. `dql_completed` assumes one completer. Rare (error paths only), but a corrupted DQL can stall the queue or hit the `BUG_ON`. | patch 0001 |
| A3 | 3868 (`tx_bottom`) with 3219 and 3428 | correctness (stats) | When a fill fails, `tx_bottom` adds `agg->skb_num` to `tx_dropped`, but `r8152_tx_agg_fill` (3219) and `r8152_tx_agg_sg_fill` (via `rtl_drop_tx_skb`) already counted the same drops. Double count. | patch 0002 |
| A4 | 2623 with 33379 | efficiency | RX buffers are 48 KiB, allocated with `alloc_pages(order 4)` = 64 KiB, so 25% of each is never used (100 aggs by default = 1.6 MiB idle). When `rtl_get_free_rx` has to grow (3608), it makes an order-4 `GFP_ATOMIC` allocation from softirq; under fragmentation that fails silently, and the frame falls back to the copy path. | report upstream; no patch |
| A5 | 4193 (`tasklet_schedule` in `start_xmit`) | latency | B1 candidate. Measured with bpftrace (`bpf/hops.bt` v3, 20,557 samples, 0 stale): the time from the oldest waiting `start_xmit` entry to `bottom_half` entry, keyed by the tasklet pointer. The mode is the **512 ns-1 us bucket (median about 0.7 us), mean 2.0 us**. 87% are under 4 us, 97% under 8 us, and 0.5% over 16 us (max bucket 256-512 us). The v2 run gave the same picture. The sample includes the rest of `start_xmit` and three kprobes, so it is an upper bound on what inlining removes. The first version of the script keyed by CPU and reported a tail out to 128 ms; Copilot flagged the mis-correlation on PR #14, and that tail was an artefact. Inlining also has traps: the fill functions take `netif_tx_lock` (3187, 3472), which would deadlock inside `ndo_start_xmit`, and two concurrent fills could reorder frames. Gain under 1 us p50, at most about 2 us mean. | **rejected** (below the 3 us bar; still well under it at p50) |
| A6 | 4556-4590 (`r8153_set_rx_early_size`) | latency | B2 candidate. Early size is a fill threshold: the device ends the bulk transfer when this much data is buffered. A 16 KiB message is about 18 KiB with descriptors. A threshold below that splits the message, and the tail then waits for the timer anyway. A threshold above it never fires before the timer. The end of a message is flushed by the aggregation timer (`rx-usecs`), which is already tunable. | **rejected** |
| A7 | 4534 | latency | `USB_RX_EARLY_TIMEOUT` is hardcoded to 640 ns for the 8156B/8157/8159. It is already small. | no change |
| A8 | 13708, 13822, 30274, 30464, 30643, 30868 (+ 13570-13576) | convenience | The default coalesce of 15 us is hardcoded per chip, so `rx-usecs 5` must be reapplied by ethtool after every probe or reset. | patch 0003 (`rx_coalesce_ns` module param); no latency change beyond the knob |
| A9 | 3288-3355 (`rtl_skb_check`) + 3418 | latency, small | TCP transmits clones, and the descriptor is pushed into the headroom, so `pskb_expand_head` (or `__pskb_pull_tail`) runs on some TX skbs. Measured: 272 `pskb_expand_head` calls at 0.5-2 us and 3,416 `__pskb_pull_tail` calls per 3,000 round trips. Worth well under 1 us per round trip. | not patched |
| A10 | 3195, 3480 | latency, small | `usb_autopm_get_interface_async` on every TX URB, even with runtime PM off (`power/control=on`): about 0.3 us median. | not patched |
| A11 | (xHCI, not r8152) | latency | **`usb_submit_urb` takes 2-4 us per TX URB** (15,912 samples; 75% in 2-4 us). This is most of the 2-8 us TX bottom half. It covers xHCI TRB queueing and doorbell, plus IOMMU mapping of the scatterlist (nuc2 runs the IOMMU in `DMA-FQ`, lazy mode). Options, untested: `iommu=pt` (needs a reboot) or the driver's non-SG copy mode (one contiguous buffer, one mapping; needs a reload). Best case is about 1-2 us. | noted; needs a reboot or reload to test |
| A12 | 2341-2409, 3616-3835 | measured, not a driver hop | RX enqueue → first frame of that aggregate handed to the stack (bpftrace `hops.bt` v3). The stamp is taken at `read_bulk_callback` only when the URB will be queued (status 0, length ≥ 60). It is keyed by the aggregate's page and consumed by the first `skb_add_rx_frag()` on that page, so every sample belongs to one aggregate (29,396 full-size-frame aggregates; small copied frames give no sample). Result: **median 8-16 us, mean 15.4 us**, 18% under 2 us, 12% over 32 us. That is not a driver hop. It includes (a) the time nobody polls, because nuc2's spinning server is in its own send path (TX bottom half 2-8 us plus TCP), (b) earlier aggregates being processed in the same poll, and (c) the allocation churn in A14. **The critical-path share cannot be isolated with this method, so no RX driver-hop number is claimed.** The earlier versions of this row (0.25-1 us, then 4-8 us) came from timestamps that were not tied to the aggregate; Copilot rounds 1-2 on PR #14 caught both. nuc2 has `net.core.busy_read=busy_poll=50` set globally, so `r8152_poll` runs about 45 times per USB completion from the busy-poll loop. | no number claimed |
| A14 | 3586-3613 (`rtl_get_free_rx`), 2615-2650 (`alloc_rx_agg`) | latency, candidate | **RX aggregate alloc/free churn in the NAPI poll.** bpftrace (`bpf/rxalloc.bt`, `trackA-bpf-rxalloc.log`): 2,708 **order-4 (64 KiB) page allocations inside `r8152_poll` in 3,000 round trips**, about one per round trip. The pool is capped at `rx_pending` (100), so each allocation is matched by a free: `rtl_get_free_rx` frees a surplus aggregate once `rx_agg_free_ref` runs out, then allocates a new one with `GFP_ATOMIC` as soon as none is free (pages are still held by skbs in the socket queue). Allocations inside the poll take 0.13-16 us; the slow 1-16 us group (about 4,000 calls) matches the order-4 count. This sits before the first frame of an aggregate reaches the stack, so it may be on the critical path. Estimated 1-5 us per round trip, unmeasured. | patch 0004 (`rx_agg_keep`, runtime-writable module param, default off); compile-tested; needs one module load, then a live A/B |
| A13 | 4144-4196 | none | `start_xmit` reads `tx_free` without the lock to decide whether to schedule the tasklet. A stale read only delays the send to the next completion, which reschedules the tasklet (2460, 2522). Benign; mainline does the same. | no change |

Things checked and found equal to mainline (no finding): the RX budget handling and `rx_queue` spill, URB
resubmission on error, `-EPROTO` handling (one-jiffy delayed NAPI kick, deliberate), and the link-change interrupt
path. The DKMS driver adds BQL, which mainline r8152 does not have; A1 and A2 come from that addition.

### Upstream report candidates (to Realtek / the awesometic DKMS packaging)

1. A1 and A2: BQL producer and completer serialization (patch 0001 is a working fix).
2. A3: `tx_dropped` double count (patch 0002).
3. A4: 48 KiB RX buffers in order-4 pages, with atomic high-order refills from softirq. Suggest 64 KiB buffers (use the
   whole allocation) or page-fragment buffers.
4. Minor: the code has an `sg_en` sysfs attribute (`r8152.c:34326`), but this build does not expose it under
   `/sys/class/net/<if>/`, so SG mode cannot be switched for diagnosis.
5. Packaging (to awesometic/realtek-r8152-dkms, not Realtek), found by the Copilot review of PR #14 and checked
   against the files. The `dkms-install.sh`/`dkms-remove.sh` package name `r8152` does not match `dkms.conf`'s
   `realtek-r8152`. `src/Makefile`'s `install_rules` points at a rules file that is not in `src/`. `debian/install`
   puts the udev rules in `/tmp`, which `postinst` needs on every configure. `dkms-remove.sh` checks the exit status
   of `rm -rf` instead of `dkms remove`. Details in `tools/r8152-audit/src/VENDORED.md`. The vendored copy stays
   unmodified, and our install path (`tools/r8152-audit/patches/README.md`) calls `dkms` directly with
   `realtek-r8152`.

## Track A: measurements (knobs only; nuc2 USB 10G, Spark client, 16 KiB = request and reply of 16 KiB each way)

Method: `rrlat` (TCP, `TCP_NODELAY`) and the fixed `udppp` (UDP, 12 x 1472 B datagrams, reply bytes validated).
Both ends spin with `cpu_dma_latency 0`, 3,000 rounds (UDP drops the first 200), client source port 40000 (Spark
bond slave mlx5 both ways), server port 5555. `iperf3` runs 10 s each way. Driver counters (`ethtool -S`) were read
before and after every set; they did not change (`rx_missed 1151` and `tx_errors 1` predate the audit). Values in us, written
p50 / p90 / p99 [min].

| config | TCP 16 KiB | UDP 16 KiB | UDP 64 B | iperf3 nuc2→Spark / Spark→nuc2 | xHCI IRQ per round trip |
|---|---|---|---|---|---|
| stock (IMOD 40 us, rx-usecs 15) | 108 / 142 / 189 [83] | 182 / 219 / 244 [129] | 44.0 / 79.7 / 129 [36.5] | 9.39 / 9.38 Gb/s | 3.2 |
| IMOD 0 + rx-usecs 5 (run 1) | 84 / 148 / 214 [70] | 131 / 215 / 242 [109] | 37.2 / 64.2 / 84.0 [32.6] | 9.39 / 9.38 Gb/s | 7.6 |
| IMOD 0 + rx-usecs 5 (run 2) | 81 / 152 / 180 [73] | 138 / 224 / 248 [107] | 39.3 / 53.8 / 81.2 [32.1] | - | 6.4 |
| same, under bpftrace (3 runs) | 82-87 / 145-151 / 178-214 [71-74] | - | - | - | - |
| same, nuc2 qdisc `fq` → `pfifo_fast` (2 runs each) | fq 81 / 148-154 / 182; pfifo 81-85 / 147-151 / 179-180 | - | - | - | - |

This reproduces the earlier session (`rtt/results.txt`: 118 → 81-86 us p50). TCP pacing by `fq` on nuc2 makes no
difference. UDP as 12 separate datagrams stays far behind TCP (TSO + GRO): see A4 in the earlier notes.

## Track B: the onboard 2.5GbE (Intel I226, `igc`, `enp86s0`)

`enp86s0` is the **backup slave of the same bond**, cabled to the Omada root switch. Steering means making it the
active slave. That was done for about 90 seconds of measurement. A systemd timer was set to undo it after 25 minutes
as a safety net; it was stopped once the bond was restored by hand. Then the bond was put back on `enx34c8d6b3077e`
(checked in `/proc/net/bonding/bond0`). igc runs in queue-pair mode, so `rx-usecs` sets both RX and TX moderation;
`tx-usecs` cannot be set on its own.

| config | TCP 16 KiB | UDP 16 KiB | UDP 64 B | iperf3 nuc2→Spark / Spark→nuc2 |
|---|---|---|---|---|
| stock (`rx-usecs 3` = dynamic conservative ITR) | 196 / 354 / 547 [159] | 193 / 242 / 251 [165] | 48.9 / 50.3 / 53.1 [31.9] | 2.35 / 2.33 Gb/s (112 retr) |
| `rx-usecs 0` (no moderation) | **168 / 173 / 190 [159]** | **161 / 168 / 202 [151]** | **36.9 / 38.1 / 43.0 [31.2]** | 2.35 / 2.32 Gb/s (326 retr) |
| + `SO_BUSY_POLL 50` both ends | 166 / 182 / 201 [156] | 162 / 169 / 183 [152] | 39.0 / 40.7 / 45.5 [32.8] | - |
| + busy poll + pinned (nuc2 CPU 3, Spark CPU 4) | 181 / 190 / 205 [164] | 166 / 172 / 217 [155] | 39.6 / 40.9 / 48.2 [35.4] | - |

`rx_missed_errors` and `rx_fifo_errors` went from 0 to 3 during the unmoderated runs: the I226 dropped a few frames
under the iperf3 bursts. The Spark→nuc2 retransmits come from the 10→2.5 Gb/s step at the switch. Busy polling and
pinning add nothing; nuc2 already has `busy_read=50` globally.

The 2.5G is the steadier link: p90 and p99 sit within 25 us of its p50. But its floor is the wire. The 16 KiB
"request spread at server" is 54 us, which is the time 12 full frames take at 2.5 Gb/s.

## Track C: link and switch level

| item | what was found | A/B | result |
|---|---|---|---|
| EEE | nuc2 USB 10G: `enabled - inactive`, Tx LPI off (partner does not advertise). nuc2 I226: disabled. Spark r8127: disabled. Spark mlx5: not applicable (DAC). The r8152 driver advertises 100M/1G/10G EEE for the 8159 (`r8152.c:33384`) but negotiates nothing here. | not run: there is no active LPI to remove. `ethtool --set-eee` on the r8152 restarts autonegotiation, which would flap the bond primary for nothing | **no gain available**. EEE needs both ends; with every host end off or inactive, LPI cannot be in use on these links |
| Flow control | nuc2 USB 10G off/off. nuc2 I226 RX on / TX off. Spark r8127 on/on but negotiated off. Spark mlx5 forced on/on. **All pause counters are 0** on nuc2 (both NICs) and on the Spark (mlx5, r8127). | not run: no pause frames were sent or received in 7 days of uptime, including the iperf3 runs | not a factor for ping-pong. Leave it |
| Jumbo frames | Driver maxima: r8152/8159 16362, I226 9216, r8127 9194, mlx5 9978. nuc2 `bond0` 1500; **Spark `bond0` and `bond0.3` 1500**; flannel MTU 1370. | **blocked**: a jumbo path needs the Spark bond MTU raised, which this audit may not touch. `ping -M do -s 8972` cannot leave nuc2 at MTU 1500 | estimate below |
| Switch forwarding | 10G path: Lenovo/IBM RackSwitch G8124-E (NOS 7.7.5, mgmt 192.168.49.50, LLDP from the Spark): **cut-through, about 570 ns** ([Lenovo Press TIPS1271](https://lenovopress.lenovo.com/tips1271-lenovo-rackswitch-g8124e)). 2.5G path: Omada root switch (model not visible from the hosts: nuc2 has no lldpd) then the uplink to the G8124-E. Omada access switches are store-and-forward. | - | per-hop cost in the arithmetic below |
| Spark bond slave (layer3+4 hash) | Spark `bond0` = 802.3ad of r8127 (10GBASE-T) and mlx5 (DAC), both to the G8124-E. The source port chooses the Spark's TX slave; the G8124-E's LAG hash chooses the Spark's RX slave. | 4 source ports, IMOD 0 + rx5 (`trackC-bond-hash.log`) | **mlx5 both ways: TCP 82-87 p50, UDP 125-137. r8127 both ways: TCP 98, UDP 169. Mixed: TCP 88, UDP 152.** The r8127 side costs about 16 us TCP and 40 us UDP per round trip. That is one 10GBASE-T PHY pair (about 2-3 us per PHY each way) plus its moderation (`rx-usecs 2, rx-frames 32, tx-usecs 8, tx-frames 32`) |
| Other Omada port features | Only matter on the 2.5G path, which loses anyway. | - | listed for Haley below |

### Jumbo estimate (not measured)

At MTU 9000 a 16 KiB message is 2 frames instead of 12. Each way that saves about 10 x 90 B of headers, preamble and
gap (0.7 us at 10G, 2.9 us at 2.5G), plus some per-frame host work (small: TSO and GRO already batch). The cost is on
store-and-forward hops: every such hop adds one *largest-frame* time, 7.2 us at 10G and 29 us at 2.5G for a 9000 B
frame, against 1.2 and 4.9 us at 1500 B. On the cut-through G8124-E path that cost is near zero, so jumbo might save
about 2-5 us per round trip at 10G (0.3-0.7 ms per token). On the 2.5G path through a store-and-forward Omada, jumbo
makes things **worse** by about 24 us per hop each way. Not worth a Spark MTU change on its own. If it is ever done,
flannel (VXLAN, MTU 1370) has to be checked afterwards.

### For Haley: switch-side items (nothing was changed on a switch)

The latency-relevant switch is the **G8124-E**, not the Omada. On its console (ISCLI, NOS 7.7):

```
show interface port 11 | 12 detail            ! Spark r8127 port and nuc2 USB 10G port: check errors, speed, flow control
show portchannel information                  ! the Spark's LACP trunk: members, state
show running-config | include thash           ! current trunk hash; layer 3 + layer 4 port hash makes the RX slave follow the source port
show interface port <spark mlx5 port> counters
```

To steer the Spark's RX side onto mlx5, the trunk hash must include the L4 ports. On NOS 7.x that is the
`portchannel thash` family of commands. **Check the exact syntax in the G8124-E 7.7 ISCLI reference before changing
it**; I could not confirm it from here. The simpler fix is on the host: have the engine pick source ports that hash
to mlx5 in both directions (40000 and 40001 do today), or take r8127 out of the latency path.

Omada (2.5G path only, so only relevant if `enp86s0` ever carries TP traffic; field names vary a little between
controller versions):

- Devices → (root switch) → Ports → edit the `enp86s0` port: check **EEE** (Energy-Efficient Ethernet) is off and
  **Flow Control** is off. Low value: the host side already has EEE disabled.
- Settings → Wired Networks → LAN → Profiles → (profile on that port): **Loopback Control** / **Spanning Tree** and
  **Storm Control** do not add per-frame latency at these rates. Leave them on for safety.
- Devices → (root switch) → Config → General → **Jumbo**: only matters if a jumbo path is ever wanted. See the estimate
  above: jumbo hurts on a store-and-forward 2.5G hop.
- 802.1p/DSCP queueing: only helps when the port is congested. The ping-pong measurements had no competing traffic,
  and the 10G G8124-E path is the one to use. Not worth configuring now.

## Per-token arithmetic

Link budget (`docs/EXACT_TENSOR_PARALLEL.md` section 4): about 140 waits per token, each a 16 KiB request plus a
16 KiB reply. A 16 KiB TCP message is 12 frames (MSS 1448), about 12 x 1538 B = 18.5 KB on the wire including
preamble and inter-frame gap.

| | 10G (USB RTL8159, G8124-E, Spark mlx5) | 2.5G (I226, Omada + uplink, Spark mlx5) |
|---|---|---|
| serialization per direction | 18.5 KB x 8 / 10 Gb/s = 14.8 us | 18.5 KB x 8 / 2.5 Gb/s = 59.1 us |
| serialization per round trip | 29.5 us | 118.2 us |
| switch hops (one extra frame time per store-and-forward hop, each way) | cut-through G8124-E: about 0.6 us x 2 | Omada S&F at 2.5G egress: 4.9 us x 2, plus the G8124-E: 0.6 us x 2 |
| EEE / flow control | no change (not active / no pause frames) | no change |
| jumbo (estimate) | -2 to -5 us per round trip | +24 us or more per hop each way (worse) |
| **measured round trip, best config, p50 / p90** | **81-84 / about 150 us** | **166-168 / 173-182 us** |
| **per token at p50 (140 x RTT)** | **11.5 ms** | **23.4 ms** |
| per token at p90 (pessimistic) | 21 ms | 24.5 ms |
| per token, Spark flow on r8127 instead of mlx5 | 13.7 ms (98 us p50) | - |
| bulk throughput (iperf3) | 9.39 Gb/s | 2.35 Gb/s |

The measured difference (about 85 us per round trip, 11.9 ms per token) matches the serialization difference (89 us)
almost exactly. Every software and driver lever left on the NUC side is single-digit microseconds. **10G wins per
token by about 12 ms at p50**, and it still wins on the pessimistic p90 basis (21 against 24.5 ms) and on bulk
bandwidth (4 times).

**Dual use** (10G for bulk, 2.5G for the latency-critical waits) does not pay: the 2.5G is slower at the waits
themselves. Its only advantage is a tighter tail (p99 190 against 180-214), which is not enough to offset 85 us at
p50 on every wait. Keep the 2.5G as the bond's failover.

What is left on the 10G path, ranked by size:
1. Keep the Spark side on mlx5 (choose source ports; -16 us TCP per round trip versus r8127). Free.
2. The knobs from the earlier session, made persistent (IMOD 0, rx-usecs 5, spinning receiver): -25 us. Not yet
   persistent on nuc2; this audit left it at stock.
3. `iommu=pt` or the non-SG TX mode: about 1-2 us, needs a reboot or reload.
4. Driver patches: B1 under 1 us, not worth loading. Patch 0004 (`rx_agg_keep`) targets the RX aggregate
   allocation churn (A14). It is the only driver change with a plausible 1-5 us, and it needs one module load to
   test. 0001/0002 are for correctness.

The floor remains about 70 us min / 80 us p50 for 16 KiB on this adapter, so the earlier verdict stands: the
NUC route stays roughly level with today unless the link becomes PCIe (RoCE) or Thunderbolt.

## State of nuc2 after the audit

Restored and checked:
- xHCI IR0_IMOD back to `0x000000a0` (40 us) after every run.
- `ethtool -C enx34c8d6b3077e rx-usecs 15` (stock).
- `ethtool -C enp86s0 rx-usecs 3` (stock; the first restore attempt with `tx-usecs` failed in queue-pair mode and was
  redone, see the end of `trackB-2g5.log`).
- `bond0` active slave `enx34c8d6b3077e`; the transient `audit-bond-restore` timer stopped and gone.
- qdisc on `enx34c8d6b3077e` back to `fq` with default parameters (the handle number changed from `0:` to `8002:`;
  this has no effect).
- No module loaded or unloaded, no DKMS state changed, no reboot. EEE, pause and MTU settings were not touched.

Leftover check (after Copilot round 2): no `rrlat`, `udppp`, `udpgso` or `bpftrace` process is running on nuc2 or the
Spark. `measure.sh` now traps EXIT, INT, TERM and HUP. On exit it stops the nuc2 servers (by pid file, then
`pkill -x`) and any client still spinning on the Spark, so an interrupted run cannot leave a `-S -L 0` process
burning a core with C-states held off. A killed process's `/dev/cpu_dma_latency` fd is closed by the kernel, which
drops the PM QoS request. One standing holder exists on the Spark, and it is not from this audit: a container
started Thursday 2026-11-19 holds `/host-dev/cpu_dma_latency` at 0 permanently (`sh -c 'exec 3>/host-dev/cpu_dma_latency ...'`,
PIDs 16480 and 3769774). So the Spark side ran with deep C-states off for every measurement, before and during this
audit.

Added: `~/kf/rtt-audit/` (fixed udppp, rrlat, xhci_imod.py, bpftrace scripts) on nuc2 and the Spark, and
`~/kf/r8152-audit-build/` (patched source and `r8152.ko`, not installed) on nuc2. Stray files in `/tmp`:
`audit.*` pid files and bpftrace output.

## Files

- `tools/r8152-audit/measure.sh`: one measurement set (TCP 16 KiB, UDP 16 KiB, UDP 64 B, iperf3, counters).
- `tools/r8152-audit/bpf/hops.bt` (v3: samples keyed by tasklet, URB and RX-aggregate page, not by CPU), `txbh.bt`,
  `rxalloc.bt`: driver hop timing. v3 also gives the TX URB time from submission to completion, matched per URB:
  8-32 us for 77% of URBs, no failed submissions.
- `tools/r8152-audit/patches/`: 0001-0004 and the README (compile, DKMS side-by-side, bond-safe swap, nuc1 notes).
- `docs/evidence/glm-windows-2026-10-30/tp/rtt/audit/`: `trackA-knobs.log`, `trackA-bpf-hops.log`,
  `trackA-bpf-txbh.log`, `trackA-bpf-rxalloc.log`, `trackB-2g5.log`, `trackC-readonly.log`, `trackC-bond-hash.log`, `trackC-qdisc.log`.
