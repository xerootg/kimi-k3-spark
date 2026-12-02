#!/usr/bin/env python3
# xhci_imod.py: read or set the xHCI interrupter-0 moderation interval (IR0_IMOD) live through /dev/mem.
# Non-persistent: the register goes back to the kernel default (40 us) on the next xhci reset/resume/reboot.
# usage: xhci_imod.py BAR0_HEX [interval_in_250ns_units]       (0xa0 = 160 = 40 us is the Linux default)
import mmap, os, struct, sys
bar = int(sys.argv[1], 16)
fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
m = mmap.mmap(fd, 0x10000, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=bar)
rtsoff = struct.unpack_from("<I", m, 0x18)[0] & ~0x1f
off = rtsoff + 0x24
cur = struct.unpack_from("<I", m, off)[0]
print(f"IR0_IMOD was 0x{cur:08x}: interval {cur & 0xffff} x 250ns = {(cur & 0xffff) / 4:.2f} us")
if len(sys.argv) > 2:
    # IMOD is {IMODC counter: bits 31..16, IMODI interval: bits 15..0}; change only the interval, keep the counter
    v = (cur & 0xffff0000) | (int(sys.argv[2], 0) & 0xffff)
    struct.pack_into("<I", m, off, v)
    now = struct.unpack_from("<I", m, off)[0]
    print(f"IR0_IMOD now 0x{now:08x}: interval {now & 0xffff} x 250ns = {(now & 0xffff) / 4:.2f} us")
