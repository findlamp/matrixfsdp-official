#!/usr/bin/env python3
"""M2 multi-node scaling driver (8 nodes x 8 GPUs etc.).

The single-node bench (test/fsdp/bench_fsdp2_compare.py) uses mp.spawn + file:// init
and set_device(rank), so it CANNOT run across nodes. This driver is launched by
**torchrun** (env:// rendezvous) -- one process per GPU -- and reuses the bench's exact
timing path (``_phase_timing_mode``) over a 1D DeviceMesh spanning ALL ranks (full ZeRO-3
shard across every GPU, so the baseline's per-step optimizer gather crosses node
boundaries maximally -- the regime owner-Muon should win biggest).

Rank 0 appends one parseable ``M2ROW ...`` line per mode to --log. Modes:
  fsdp2                                          = B0 naive (stock torch.optim.Muon)
  fsdp2_muon_tuned                               = B1 tuned (gather-once + local NS)
  matrix_owner_muon_role_greedy_custom_collective = SUT (MatrixFSDP owner-Muon)

Launch via run_m2_multinode.sh (torchrun on every node). CPU smoke:
  torchrun --nnodes=1 --nproc_per_node=2 bench_multinode.py --device cpu --modes fsdp2 ...
"""
import argparse
import os
import sys

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

# Import the (tracked) bench harness by path so this file can live under paper/experiments/.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "test", "fsdp"))
import bench_fsdp2_compare as B  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-node M2 scaling driver (torchrun-launched).")
    ap.add_argument("--modes", nargs="+", required=True)
    ap.add_argument("--model", default="transformer_split_qkv")
    ap.add_argument("--unit", default="block")
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--intermediate", type=int, default=16384)
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    ap.add_argument("--optimizer", default="muon", choices=("sgd", "adamw", "muon"))
    ap.add_argument("--activation-checkpoint", action="store_true")
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--log", default="/tmp/m2_results.txt")
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(world)))
    nnodes = max(1, world // max(1, local_world))

    backend = "nccl" if args.device == "cuda" else "gloo"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)  # env:// rendezvous from torchrun
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else "cpu")
    # 1D mesh over ALL ranks -> full ZeRO-3 shard across every GPU on every node.
    mesh = init_device_mesh(args.device, (world,), mesh_dim_names=("dp_shard",))

    cfg = B.FSDP2CompareConfig(
        world_size=world, device=args.device, model=args.model, unit=args.unit,
        layers=args.layers, hidden=args.hidden, intermediate=args.intermediate,
        heads=args.heads, seq_len=args.seq_len, batch_size=args.batch_size,
        dtype=args.dtype, optimizer=args.optimizer,
        activation_checkpoint=args.activation_checkpoint,
        warmup_steps=args.warmup_steps, steps=args.steps,
    )

    if rank == 0 and not os.path.exists(args.log):
        with open(args.log, "a") as f:
            f.write("# M2ROW fields: world nodes mode model seq batch zero_ms fwd_ms bwd_ms "
                    "step_ms total_ms peak_alloc_mb peak_reserved_mb\n")

    for mode in args.modes:
        try:
            row = B._phase_timing_mode(mode, cfg, mesh, device)
            ok, err = True, ""
        except Exception as exc:  # noqa: BLE001 -- record + continue to next mode
            row, ok, err = None, False, repr(exc)
        dist.barrier()
        if rank == 0:
            if ok and row is not None:
                line = (
                    f"M2ROW world={world} nodes={nnodes} mode={mode} model={args.model} "
                    f"seq={args.seq_len} batch={args.batch_size} "
                    f"zero_ms={row.avg_zero_grad_ms:.3f} fwd_ms={row.avg_forward_ms:.3f} "
                    f"bwd_ms={row.avg_backward_ms:.3f} step_ms={row.avg_step_ms:.3f} "
                    f"total_ms={row.avg_total_ms:.3f} peak_alloc_mb={row.peak_memory_mb:.1f} "
                    f"peak_reserved_mb={row.peak_reserved_mb:.1f}"
                )
            else:
                line = f"M2ROW world={world} nodes={nnodes} mode={mode} ERROR={err}"
            print(line, flush=True)
            with open(args.log, "a") as f:
                f.write(line + "\n")
        dist.barrier()

    if rank == 0:
        with open(args.log, "a") as f:
            f.write(f"# done world={world} nodes={nnodes}\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
