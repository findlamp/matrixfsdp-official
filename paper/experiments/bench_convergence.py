#!/usr/bin/env python3
"""M3 convergence driver: does owner-Muon train *identically* to gathered Muon?

Per-step numerical equivalence (rtol 1e-5) is already shown; this checks the trajectory does
not drift over a real run (bf16 Newton-Schulz reduction-order noise must not accumulate). For
each mode we build the SAME model init and feed the SAME (fixed) batch, train ``--steps``, and
log per-step loss. Overlaying the curves (Fig 5) shows owner-Muon and gathered (FSDP2) Muon
track each other; AdamW (optional 3rd mode) gives a visibly different curve as a sanity that the
task is non-trivial.

torchrun-launched (env://), one process per GPU. CPU smoke:
  torchrun --nnodes=1 --nproc_per_node=2 bench_convergence.py --device cpu \
    --modes fsdp2 matrix_owner_muon_role_greedy_custom_collective ...
Rank 0 appends ``CONVROW mode=... step=... loss=...`` to --log.
"""
import argparse
import os
import sys

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "test", "fsdp"))
import bench_fsdp2_compare as B  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="M3 convergence driver (torchrun-launched).")
    ap.add_argument("--modes", nargs="+", required=True)
    ap.add_argument("--model", default="transformer_split_qkv")
    ap.add_argument("--unit", default="block")
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--intermediate", type=int, default=8192)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16", "float16"))
    ap.add_argument("--optimizer", default="muon", choices=("sgd", "adamw", "muon"))
    ap.add_argument("--activation-checkpoint", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--log", default="/tmp/m3_convergence.txt")
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if args.device == "cuda" else "gloo"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else "cpu")
    mesh = init_device_mesh(args.device, (world,), mesh_dim_names=("dp_shard",))
    dtype = B._torch_dtype  # helper for dtype-string -> torch.dtype

    cfg = B.FSDP2CompareConfig(
        world_size=world, device=args.device, model=args.model, unit=args.unit,
        layers=args.layers, hidden=args.hidden, intermediate=args.intermediate,
        heads=args.heads, seq_len=args.seq_len, batch_size=args.batch_size,
        dtype=args.dtype, optimizer=args.optimizer,
        activation_checkpoint=args.activation_checkpoint, steps=args.steps,
    )

    if rank == 0 and not os.path.exists(args.log):
        with open(args.log, "a") as f:
            f.write("# CONVROW fields: mode step loss  (same init + same fixed batch per mode)\n")

    for mode in args.modes:
        # Identical model init and identical fixed batch for every mode -> comparable trajectories.
        torch.manual_seed(args.seed)
        model = B._make_model(cfg).to(device=device, dtype=dtype(cfg))
        model, opt = B._prepare_mode(mode, model, mesh, cfg)
        torch.manual_seed(args.seed + 1000)
        x, target = B._make_inputs(cfg, device)
        for step in range(args.steps):
            opt.zero_grad(set_to_none=True)
            loss = B._loss(model(x), target)
            loss.backward()
            opt.step()
            lt = loss.detach().float().clone()
            dist.all_reduce(lt, op=dist.ReduceOp.AVG)
            if rank == 0:
                with open(args.log, "a") as f:
                    f.write(f"CONVROW mode={mode} step={step} loss={lt.item():.8f}\n")
        dist.barrier()
        if rank == 0:
            print(f"[rank0] {mode}: done {args.steps} steps", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
