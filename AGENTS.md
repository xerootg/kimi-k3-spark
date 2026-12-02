# AGENTS.md: start here

This file is the starting point for any agent (or person) working on this repo, on the llama.cpp fork it builds,
or on the machines that run it. It is deliberately free of addresses, credentials and console details: those live
in the owner's private notes on her workstation, not in a public repo. Keep it that way.

## What this project is

The owner runs her own inference platform: a fork of llama.cpp she treats as her own code, deployed on hardware she
owns, serving one large MoE model (currently GLM-5.3-Flash). The standing goal is **the most tokens per second for a
single stream, with bit-exact output**. "Math is math; a different answer is wrong." Distributed inference across her
boxes is the long-running theme; each piece of work (a kernel, a cache policy, a link measurement, a driver audit)
serves that one goal, and every session must leave the next one a clean starting point.

## The repos

- **xerootg/llama.cpp, branch `main`**: upstream `ggml-org/llama.cpp` at the commit recorded as `LLAMA_UPSTREAM_SHA`
  in `versions.env`, followed by our changes as ordinary commits (one per former patch, same order, each commit message
  carrying its design text). New engine work is a branch and PR on the fork, then a `LLAMA_SHA` bump here.
- **This repo (xerootg/kimi-k3-spark)**: the ops side. `versions.env` pins the fork commit; `docker/` builds the
  images; `.github/workflows/images.yml` publishes `ghcr.io/xerootg/llamacpp-spark:<fork sha>-g<repo sha>` and the
  CPU RPC worker; `fork-pin.yml` refuses a `LLAMA_SHA` that is not on the fork's `main` or does not descend from
  upstream. `archive/patches/README.md` is the design record of every engine change (expert store, LFU eviction, split
  expert GEMV, exact batching, elastic KV, batch-invariant decode, device bank, GDN fusions, routing trace). The
  documents that carry the state of the project:
  - `docs/roadmap.md`: decisions, in order, with dates.
  - `docs/experiments.md`: the ledger. Every measured window, with its evidence path. A number not in the ledger with
    evidence under `docs/evidence/` is not a result.
  - `docs/GLM-STATUS.md`: what is deployed and with which knobs.
  - `docs/EXACT_TENSOR_PARALLEL.md`: the design for exact (bit-identical) tensor parallelism across boxes and the
    per-token link budget that decides whether a partner box pays.
  - `docs/NUC-R8152-AUDIT.md`: the USB 10G driver audit and the 2.5G comparison.
  - `tools/`: measurement and analysis tools (`glm53/`, `exacttp/`, `bitexact/`, `r8152-audit/`).
- **The GitOps repo** (private) pins the image tag and all `LLAMA_*` / `GGML_*` knobs for each deployment. The
  deployment's replica count is ignored by the sync tool, so scaling to zero for a canary is safe.

## The hardware, in classes (details are private)

- **The serving box**: an NVIDIA DGX Spark (GB10, aarch64, unified memory, roughly 220 GB/s). Decode is DRAM-bandwidth
  bound at about 9.3 GB per token for the current quant; shipped single-stream is 17.49 tok/s, the ceiling on this box
  is about 19-20. It has a LACP bond of an onboard 10G port and one lane of a ConnectX-7; the other three breakout
  lanes cannot be used (the firmware stores a port split but never applies it, and a pending split kills the ports).
  Never power this box off remotely; warm reboots are fine. A kernel bus reset of the NIC plus driver rebind is the
  recovery when its ports come up dead.
- **A GH200** on loan: training and testing only, not a product box. Same image, `sm_90`. Its lever is the HBM expert
  tier size, not the split path.
- **Two x86 NUCs** with USB 10G adapters (Realtek DKMS driver) on a bond that also carries the cluster overlay: never
  unload that driver live. Best 16 KiB round trip to the serving box is about 82 us after host tuning; the driver is
  not the bottleneck and the onboard 2.5G path loses by about 12 ms per token.
- **A cut-through 10G core switch**, flow control off, no EEE on any hop, jumbo frames rejected by the owner.

## Physics not to relearn

- Single-stream decode time is weight bytes divided by memory bandwidth. More boxes only help when the per-token link
  cost (about 140 synchronisation waits times the round trip, plus bytes over bandwidth) is below the bandwidth
  gained. Over USB 10G the NUCs are marginal; a partner on a PCIe NIC under 40 us round trip would pay.
- Exactness across backends is by specification: a fixed reduction order and the same arithmetic spec everywhere, so
  the answer does not depend on which box computed it.
- Dense weights cannot be "compressed out"; only dead vocabulary rows and never-routed experts are removable, and the
  routing trace tool exists to find the latter.

## How the owner wants this run

- Ask before guessing. Confirm the cost before anything that runs unattended for more than a few minutes. One
  question at a time; short replies.
- Every change goes branch, pull request, automated review loop, fix or answer every thread, re-request, merge when
  there are zero open issues and CI is green, then a container canary with the byte-identity (md5) gate, then the
  GitOps bump, then the service health check before and after. Nothing is pushed straight to `main`.
- Grunt measurement work is delegated to a subagent; the main agent verifies the numbers and merges.
- Shell discipline on the boxes: `pkill -x`, never `pkill -f`; never edit a script that is running; long runs under
  tmux with a log file; absolute paths; UTC timestamps in logs; an edit script writes before it asserts.
- Every window goes into `docs/experiments.md` with its evidence path; every decision into `docs/roadmap.md`.

## Before you start a session

1. Read `docs/roadmap.md` (last entries) and the open threads at the end of `docs/experiments.md`.
2. Check `versions.env` and the deployed image tag in the GitOps repo agree.
3. Ask the owner for the private notes if you need an address, a console, or a credential. Do not put any of those in
   this repo.
