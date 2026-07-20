"""Cross-machine gloo all_reduce smoke payload for run_multinode.sh."""

import os
import socket

import torch
import torch.distributed as dist

rank = int(os.environ["MFSDP_RANK"])
world = int(os.environ["MFSDP_WORLD_SIZE"])
dist.init_process_group(
    backend="gloo",
    init_method=os.environ["MFSDP_INIT_METHOD"],
    rank=rank,
    world_size=world,
)
t = torch.tensor([float(rank)])
dist.all_reduce(t)
expected = world * (world - 1) / 2
ok = t.item() == expected
print(
    f"rank={rank}/{world} host={socket.gethostname()} all_reduce={t.item()} "
    f"MFSDP_NODE_DONE={'OK' if ok else 'FAIL'}",
    flush=True,
)
dist.destroy_process_group()
