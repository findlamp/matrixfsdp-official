# Multi-Node Correctness Testing with Apple container machines

Local multi-node validation layer between the single-host gloo tests
(`mp.spawn`, `file://` rendezvous) and a real GPU cluster. Apple's `container`
tool (1.0, WWDC 2026) runs persistent Linux micro-VMs ("container machines");
one rank per machine exercises the cross-machine paths that single-host tests
cannot reach.

Requirements: Apple Silicon Mac, macOS 26, `container` >= 1.0, Rosetta
(`softwareupdate --install-rosetta`, needed once for `container build`).

## Working setup (verified 2026-06-12, container 1.0.0, macOS 26.2)

Everything lives in `scripts/container_multinode/`:

```bash
scripts/container_multinode/setup.sh             # one-time provisioning
scripts/container_multinode/run_multinode.sh \
  scripts/container_multinode/payload_allreduce.py    # 4-node gloo smoke
scripts/container_multinode/run_multinode.sh \
  scripts/container_multinode/payload_matrix_e2e.py   # 4-node matrix-fsdp train step,
                                                      # ledger on, numerics vs eager
```

Both payloads pass on 4 machines (node-a0/a1/b0/b1, 2 CPU / 4G each). The
design keeps exactly **one Python environment and one repo checkout**: the
host home directory is auto-mounted into every machine at the same path, the
venv lives on it (`~/.mfsdp-vmenv`, created with `--copies`), and payloads
import the repo straight from the mount. Machines' own disks stay tiny.

## Hard-won facts (1.0 quirks the scripts encode)

- **Machines need `/sbin/init` in the image.** `alpine` boots (busybox init)
  but is musl — no torch wheels. `python:3.12-slim` needs a dummy init added
  (`setup.sh` builds `mfsdp-node:latest` with `exec sleep infinity`).
- **Never create machines with `--no-boot`**: they fail forever with
  "Operation not supported by device". Create booting, then restart
  `container system` once — freshly created machines don't boot until the
  services restart.
- **`container machine run -- sh -c '...'` re-tokenizes multi-word commands**
  and silently runs the wrong thing (a bare `ls` instead of your pipeline,
  `python -c` loses its code). Always execute script files from the shared
  home; never pass multi-word commands inline.
- **Guests have no internet** when the host itself sits behind a
  localhost-only proxy (guest NAT egress refused; `127.0.0.1`-bound proxies
  unreachable from the guest). Sideload wheels: on the host,
  `pip download --platform manylinux_2_28_aarch64 --only-binary=:all:` into
  the shared home, then `pip install --no-index` in-guest. Use
  `download.pytorch.org/whl/cpu` for torch — the PyPI aarch64 wheel is the
  CUDA build and pulls `cuda-toolkit`.
- **torchrun's c10d rendezvous stalls across machines** (agents sit in join
  forever; `--rdzv-conf=join_timeout` is not honored). Static TCP init
  (`init_method=tcp://<node0-ip>:port` + explicit rank/world) works fine and
  is what `run_multinode.sh` uses. Root cause unknown — open issue.
- Machine-to-machine **TCP works, ICMP is blocked** (don't probe with ping),
  and reverse-DNS warnings (`hostname of the client socket cannot be
  retrieved`) are harmless. Pin `GLOO_SOCKET_IFNAME=eth0`.
- `container machine create` has **no `--network` and no `--disk` option**:
  machines all live on the default `192.168.64.0/24` vmnet (custom
  `container network create` subnets apply to containers, not machines), and
  the ~219M machine disk is why the env lives on the home mount.
- The stock kata kernel (6.18.15) lacks `CONFIG_NET_SCH_NETEM`/`_TBF` — no
  in-guest `tc` shaping. The recommended kernel download needs proxy env vars
  unset (`container system kernel set --recommended`); restart
  `container system` after installing it.
- Default machine size is 7 CPUs / 24G memory — always pass
  `--cpus/--memory`. Memory ballooning is partial in 1.0; watch host memory
  with several long-lived machines.

## What this layer can and cannot validate

| Can | Cannot |
| --- | --- |
| Real multi-host TCP init, one rank per machine | Anything NCCL/CUDA — no GPU; backend is gloo |
| Cross-host env consistency check (`validate_runtime_env_consistency`) with genuinely different per-host environments | Absolute performance numbers (virtual network ≠ NVLink/IB) |
| Collective ledger validation under real network timing skew (verified: `payload_matrix_e2e.py`) | Stream overlap behavior (CUDA streams don't exist on CPU) |
| Fail-fast behavior when a node dies mid-step (`container machine stop` one node) | In-guest `tc netem` shaping (kernel lacks the modules) |
| Scheduling behavior (e.g. pending-reduce caps) under genuinely slow comm — gloo async work runs in background threads, so shaped bandwidth makes reduces actually overlap with compute | torchrun c10d rendezvous (stalls; use static init) |

## Topology and shaping

Since machines cannot join custom networks, island topology is emulated
entirely with host-side dummynet on the shared vmnet: `dnctl` pipes
(bandwidth/delay/loss) plus `pfctl` rules keyed by guest IP pairs, with
`MATRIX_FSDP_TOPOLOGY_RANK_ISLANDS="0,1|2,3"` telling the runtime which ranks
are "co-located". Whether pf intercepts same-bridge VM-to-VM traffic still
needs verification; if it does not, the fallback is a custom guest kernel with
netem enabled (Containerization supports per-VM kernels).

## Test matrix (all verified 2026-06-12)

1. **Multi-node matrix-fsdp step** (`payload_matrix_e2e.py`): 4 nodes, ledger
   active, losses and updated params match eager on every rank.
2. **Env divergence** (`payload_env_divergence.py`): one machine sets one
   `MATRIX_FSDP_*` flag → all four ranks raise at scheduler init naming the
   flag; no hang.
3. **Fail-fast** (`payload_failfast.py`): the victim rank injects a hook
   fault with `MATRIX_FSDP_ABORT_ON_HOOK_ERROR=1` and aborts instantly;
   survivors detect the peer death in **0.0–0.4s** (gloo connection reset).
   With the flag on every rank, survivors' own hook errors abort them too —
   the whole job tears down in seconds.
4. **Pending-reduce cap A/B** (`payload_pending_reduce_ab.py`,
   `MFSDP_AB_BATCH` knob): over the real vmnet with comm-heavy layers,
   cap=2 (223.6 ms/step) beat cap=1 (233.4 ms/step) at batch 128 —
   directionally consistent with the GPU pipelining hypothesis. The
   opportunistic-finalize counter stayed 0 here because reduce latency
   always exceeds the inter-unit compute gap on this network; that path
   needs the comm < compute regime (GPU) to trigger.
5. **Partition** (`payload_partition.py`): the victim goes silent without
   exiting (connections stay open, no RST) — survivors with a 30s process
   group timeout error out at exactly 30.0s instead of gloo's default
   30-minute hang. Distinguishes partition (timeout-bounded) from process
   death (sub-second reset, item 3).

Host-side dummynet shaping (`dnctl`/`pfctl`) remains unverified — it needs
sudo. The A/B above sidesteps it by using genuinely comm-heavy workloads on
the real virtual network; revisit shaping if asymmetric island links are
needed.
