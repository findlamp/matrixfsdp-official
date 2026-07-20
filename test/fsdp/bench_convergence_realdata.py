#!/usr/bin/env python3
"""Real-data convergence for owner-Muon vs a full-matrix Muon reference.

The driver trains a small decoder-only LM on a flat uint16 token file and logs
next-token cross-entropy as:

    CONVROW mode=... step=... tokens=... loss=...

For a fair overlay, every mode gets the same model initialization seed and each
rank replays the same data-window stream for that rank. Different ranks use
different streams, so the run is still ordinary data parallel training.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "test", "fsdp"))

import bench_fsdp2_compare as B  # noqa: E402
from matrix_fsdp import DataParallelMeshDims  # noqa: E402

MATRIX_MODE = "matrix_owner_muon_role_greedy_custom_collective_manual_muon"


def _set_deterministic_flags(enabled: bool) -> None:
    if not enabled:
        return
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def _make_get_batch(path: str, vocab: int, batch: int, seq: int, device: torch.device, seed: int):
    generator = torch.Generator().manual_seed(seed)
    if path and os.path.exists(path):
        tokens = np.memmap(path, dtype=np.uint16, mode="r")
        token_count = len(tokens)
        if token_count <= seq + 1:
            raise ValueError(f"--data {path} has {token_count} tokens, need more than seq_len+1={seq + 1}.")

        def get_batch() -> tuple[torch.Tensor, torch.Tensor]:
            starts = torch.randint(token_count - seq - 1, (batch,), generator=generator).tolist()
            x = torch.stack([torch.from_numpy(tokens[i : i + seq].astype(np.int64)) for i in starts])
            y = torch.stack([torch.from_numpy(tokens[i + 1 : i + 1 + seq].astype(np.int64)) for i in starts])
            return x.to(device), y.to(device)

        return get_batch, "real"

    def get_batch() -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randint(0, vocab, (batch, seq), generator=generator)
        y = torch.randint(0, vocab, (batch, seq), generator=generator)
        return x.to(device), y.to(device)

    return get_batch, "RANDOM(smoke -- pass --data for real convergence)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-data convergence: owner-Muon vs DDP/FSDP2 Muon reference.")
    parser.add_argument("--data", default="", help="Flat uint16 token .bin; empty means random-token smoke.")
    parser.add_argument("--shard", type=int, default=0, help="HSDP shard width; 0 means 1D over the full world.")
    parser.add_argument("--modes", nargs="+", default=[MATRIX_MODE, "ddp_muon_tuned"])
    parser.add_argument("--vocab", type=int, default=50257)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--hidden", type=int, default=768)
    parser.add_argument("--intermediate", type=int, default=3072)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--activation-checkpoint", action="store_true")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--deterministic", action="store_true", default=True)
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    parser.add_argument("--log", default="results/m3_realdata.txt")
    parser.add_argument("--overwrite-log", action="store_true")
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if args.device == "cuda" else "gloo"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
    _set_deterministic_flags(args.deterministic)
    dist.init_process_group(backend=backend)
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else "cpu")

    if args.shard and args.shard != world and world % args.shard == 0:
        replicate = world // args.shard
        mesh = init_device_mesh(args.device, (replicate, args.shard), mesh_dim_names=("dp_replicate", "dp_shard"))
        dp_dims = DataParallelMeshDims(shard="dp_shard", replicate="dp_replicate")
        cfg_world = args.shard
    else:
        mesh = init_device_mesh(args.device, (world,), mesh_dim_names=("dp_shard",))
        dp_dims = None
        cfg_world = world

    cfg = B.FSDP2CompareConfig(
        world_size=cfg_world,
        device=args.device,
        model="decoder_lm",
        unit="block",
        layers=args.layers,
        hidden=args.hidden,
        intermediate=args.intermediate,
        heads=args.heads,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        dtype=args.dtype,
        optimizer="muon",
        activation_checkpoint=args.activation_checkpoint,
        steps=args.steps,
        dp_mesh_dims=dp_dims,
        vocab=args.vocab,
    )
    dtype = B._torch_dtype(cfg)
    tokens_per_step = args.batch_size * args.seq_len * world
    data_kind = "real" if (args.data and os.path.exists(args.data)) else "RANDOM(smoke -- pass --data for real convergence)"

    if rank == 0:
        os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
        file_mode = "w" if args.overwrite_log else "a"
        with open(args.log, file_mode, encoding="utf-8") as log_file:
            log_file.write("# CONVROW fields: mode step tokens loss (decoder_lm, real-data next-token CE)\n")
            log_file.write(
                f"# SETTINGS world={world} shard={args.shard or world} data={data_kind} vocab={args.vocab} "
                f"layers={args.layers} hidden={args.hidden} intermediate={args.intermediate} heads={args.heads} "
                f"seq={args.seq_len} batch={args.batch_size} tokens_per_step={tokens_per_step} "
                f"dtype={args.dtype} activation_checkpoint={args.activation_checkpoint} seed={args.seed} "
                f"steps={args.steps} deterministic={args.deterministic} modes={' '.join(args.modes)}\n"
            )
            log_file.write(
                "# OPTIMIZER optimizer=muon muon_lr=0.001 muon_weight_decay=0.01 "
                f"muon_momentum=0.5 muon_ns_steps=2 muon_adjust_lr_fn={B.DEFAULT_MUON_ADJUST_LR_FN} "
                "adamw_lr=0.001 adamw_weight_decay=0.01 adamw_betas=0.9,0.999 adamw_eps=1e-08\n"
            )
        print(
            f"[m3real] world={world} data={data_kind} layers={args.layers} hidden={args.hidden} "
            f"seq={args.seq_len} batch={args.batch_size} dtype={args.dtype} steps={args.steps} modes={args.modes}",
            flush=True,
        )
    dist.barrier()

    for mode in args.modes:
        torch.manual_seed(args.seed)
        if args.device == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        model = B._make_model(cfg).to(device=device, dtype=dtype)
        model, optimizer = B._prepare_mode(mode, model, mesh, cfg)
        get_batch, _ = _make_get_batch(
            args.data,
            args.vocab,
            args.batch_size,
            args.seq_len,
            device,
            args.seed + 1000 + rank,
        )

        for step in range(args.steps):
            x, y = get_batch()
            optimizer.zero_grad(set_to_none=True)
            loss = model(x, y)
            loss.backward()
            optimizer.step()
            if step % args.log_every == 0 or step == args.steps - 1:
                reduced_loss = loss.detach().float().clone()
                dist.all_reduce(reduced_loss, op=dist.ReduceOp.AVG)
                if rank == 0:
                    with open(args.log, "a", encoding="utf-8") as log_file:
                        log_file.write(
                            f"CONVROW mode={mode} step={step} "
                            f"tokens={tokens_per_step * (step + 1)} loss={reduced_loss.item():.6f}\n"
                        )
        dist.barrier()
        if rank == 0:
            print(f"[m3real] {mode}: done {args.steps} steps", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
