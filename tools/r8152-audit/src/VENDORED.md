# Vendored reference copy: realtek-r8152 2.22.1 DKMS package (unmodified)

This directory is a byte-for-byte copy of `/usr/src/realtek-r8152-2.22.1` on nuc2, taken on 2026-12-01 for the
r8152 audit (`docs/NUC-R8152-AUDIT.md`). It holds two things:

- `src/` (`r8152.c`, `compatibility.h`, `Makefile`) is Realtek's r8152 driver v2.22.1 (2026/06/03), GPL-2.0-only
  (see `LICENSE` and the SPDX header in `src/r8152.c`).
- Everything else (`dkms.conf`, `dkms-install.sh`, `dkms-remove.sh`, `autorun.sh`, `debian/`, `udev/`, the top-level
  `Makefile`) is the DKMS/Debian packaging from https://github.com/awesometic/realtek-r8152-dkms, commit `c1034ab`.
  The copy on the NUC was a clone of that repository; its `.git` directory was left out here.

It is kept **unmodified** so that line numbers in the audit match what runs on the NUCs. The only change is this file.
Checked: the sha256 of all 28 files matches nuc2's `/usr/src/realtek-r8152-2.22.1` (minus `.git`). Our changes are
patches in `../patches/`, applied to a separate copy. Do not use the scripts in this directory to install anything:
follow `../patches/README.md`, which uses `dkms` directly with the correct package name `realtek-r8152`.

## Known packaging defects (from the Copilot review of PR #14; not fixed here, reported upstream)

These are defects in the awesometic packaging, not in Realtek's driver code:

1. `dkms-install.sh:11` (and `dkms-remove.sh:11`) uses `DRV_NAME=r8152`, but `dkms.conf` declares
   `PACKAGE_NAME="realtek-r8152"`. The scripts copy the tree to `/usr/src/r8152-2.22.1` and register `r8152/2.22.1`,
   which does not match the package that `dkms.conf` describes. Removal then targets the wrong registration and
   directory.
2. `src/Makefile:27` sets `RULEFILE = 50-usb-realtek-net.rules` and is run with `make -C src/`, but the rules file lives
   in `udev/rules.d/`. `make all` / `autorun.sh` therefore fails at `install_rules` after it has already replaced the
   in-box driver.
3. `debian/install:1` installs `udev/rules.d` into `/tmp/realtek-r8152-dkms`, and `debian/postinst:37` copies the rules
   from there on every `configure`. Once `/tmp` is cleaned (reboot or tmpfiles), reconfiguring the package fails under
   `set -e`.
4. `dkms-remove.sh:22` stores the exit status of the `rm -rf` in `RESULT`, not that of `dkms remove`. A failed DKMS
   removal still deletes the source tree and reports success with exit 0, leaving the module registered.
