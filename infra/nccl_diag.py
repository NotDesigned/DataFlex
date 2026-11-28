import datetime
import os
import socket
import subprocess

import torch
import torch.distributed as dist


def run(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"<unavailable: {exc}>"


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    rank = int(os.environ.get("RANK", "-1"))
    host = socket.gethostname()
    print(
        f"[diag] host={host} rank={rank} local_rank={local_rank} "
        f"node_rank={os.environ.get('NODE_RANK')} world={os.environ.get('WORLD_SIZE')} "
        f"cuda_count={torch.cuda.device_count()} master={os.environ.get('MASTER_ADDR')}:{os.environ.get('MASTER_PORT')}",
        flush=True,
    )
    if rank in (0, -1):
        print("[diag] ip -br addr:\n" + run(["ip", "-br", "addr"]), flush=True)
        print("[diag] ip route:\n" + run(["ip", "route"]), flush=True)
        print(
            "[diag] nccl env: "
            + " ".join(f"{k}={os.environ.get(k, '')}" for k in (
                "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_NET", "NCCL_IB_DISABLE",
                "NCCL_IB_HCA", "NCCL_SOCKET_IFNAME", "NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE",
            )),
            flush=True,
        )

    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(seconds=int(os.environ.get("DIAG_TIMEOUT", "90"))),
    )
    value = torch.tensor([rank + 1.0], device="cuda")
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    expected = float(dist.get_world_size() * (dist.get_world_size() + 1) / 2)
    print(
        f"[diag] all_reduce rank={rank} host={host} value={value.item()} expected={expected}",
        flush=True,
    )
    if abs(value.item() - expected) > 1e-4:
        raise RuntimeError(f"unexpected all_reduce value: {value.item()} != {expected}")
    dist.barrier()
    if rank == 0:
        print("[diag] NCCL_ALL_REDUCE_SUCCESS", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
