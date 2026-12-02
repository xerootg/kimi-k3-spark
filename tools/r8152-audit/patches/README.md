# r8152 2.22.1 audit patches

Patches against the Realtek out-of-tree driver `realtek-r8152` 2.22.1 (DKMS source in `/usr/src/realtek-r8152-2.22.1`
on the NUCs, copied read-only to `../src/`). Findings and measurements: `docs/NUC-R8152-AUDIT.md`.

| patch | kind | what it does |
|---|---|---|
| `0001-bql-serialize-completions-and-workaround-producer.patch` | correctness | All BQL completions go through one spinlock (URB completion and tx-tasklet error paths can run at the same time; `dql_completed()` allows one completer). The checksum-workaround path calls `netdev_sent_queue()` from the tasklet; it now holds the tx queue lock like `ndo_start_xmit` does. |
| `0002-tx-dropped-double-count.patch` | correctness (stats) | `tx_bottom()` added `agg->skb_num` to `tx_dropped` after the fill functions had already counted the same drops. |
| `0003-rx_coalesce_ns-module-param.patch` | convenience | `rx_coalesce_ns` module parameter: the default RX aggregation timeout applied at chip init. `rx_coalesce_ns=5000` gives the measured best `rx-usecs 5` without an ethtool hook. No latency change beyond the ethtool knob itself. |
| `0004-rx_agg_keep-module-param.patch` | latency candidate | `rx_agg_keep` module parameter (bool, runtime-writable via `/sys/module/r8152/parameters/rx_agg_keep`, default 0 = stock). It stops `rtl_get_free_rx` from freeing surplus RX aggregates that it then has to reallocate (order 4, `GFP_ATOMIC`, inside the NAPI poll; about one per round trip measured on nuc2, audit row A14). Unmeasured; once loaded it can be A/B tested live by writing 0 or 1. |

None of these were loaded. On nuc2 the USB 10G NIC is the primary slave of `bond0`, which carries the node IP and
flannel, so the module was not reloaded (the rule for this audit). They were compile-tested on nuc2 against
6.8.0-149-generic: clean build, no warnings beyond the usual compiler-version note.

The latency patches that were on the candidate list (B1 inline `tx_bottom`, B2 RX early-size flush, B4 RX zero copy)
are not here: bpftrace on the live driver showed the TX tasklet hop is about 0.7 us median (2.0 us mean), B2 cannot help a
single 16 KiB message, and B4 is already what the driver does. See the audit doc.

## Compile only (what was done)

```
mkdir -p ~/kf/r8152-audit-build && cd ~/kf/r8152-audit-build
cp -r /usr/src/realtek-r8152-2.22.1/src .
for p in /path/to/patches/0*.patch; do patch -p1 --forward < "$p"; done
cd src && make -j8 modules KERNELDIR=/lib/modules/$(uname -r)/build
modinfo ./r8152.ko | grep -E '^(version|parm|vermagic)'
```

This touches nothing outside the build directory.

## Separate DKMS version (for a later, approved test)

Register the patched tree as its own DKMS version so the stock 2.22.1 stays registered and can be put back with one
command. Set `AUTOINSTALL="no"` so a kernel update never picks the patched version on its own.

```
sudo cp -r /usr/src/realtek-r8152-2.22.1 /usr/src/realtek-r8152-2.22.1-haley1
cd /usr/src/realtek-r8152-2.22.1-haley1
for p in /path/to/patches/0*.patch; do sudo patch -p1 --forward < "$p"; done
sudo sed -i 's/^PACKAGE_VERSION=.*/PACKAGE_VERSION="2.22.1-haley1"/; s/^AUTOINSTALL=.*/AUTOINSTALL="no"/' dkms.conf
sudo dkms add realtek-r8152/2.22.1-haley1
sudo dkms build realtek-r8152/2.22.1-haley1          # builds only; the running module is untouched
```

Swapping the loaded module takes the USB NIC down. On a NUC where that NIC is the bond's primary slave, move the
bond to the onboard port first, swap, check the new interface rejoined the bond, then move back:

```
echo enp86s0 | sudo tee /sys/class/net/bond0/bonding/active_slave
sudo dkms uninstall realtek-r8152/2.22.1 -k $(uname -r)
sudo dkms install  realtek-r8152/2.22.1-haley1 -k $(uname -r)
sudo modprobe -r r8152 && sudo modprobe r8152 rx_coalesce_ns=5000
echo 1 | sudo tee /sys/module/r8152/parameters/rx_agg_keep   # A/B: 0 = stock, 1 = keep surplus aggregates
cat /proc/net/bonding/bond0                            # enx... must be listed as a slave again
echo enx34c8d6b3077e | sudo tee /sys/class/net/bond0/bonding/active_slave
```

Back to stock: `sudo dkms uninstall realtek-r8152/2.22.1-haley1 -k $(uname -r) && sudo dkms install
realtek-r8152/2.22.1 -k $(uname -r)`, then the same reload and bond steps.

## nuc1 later

The same steps work on nuc1 (same kernel line, same DKMS package). Check `cat /proc/net/bonding/bond0` and
`ip -br a` there first: if the USB NIC is the bond primary, do the bond move above before any reload. Nothing was
installed on nuc1 in this audit.
