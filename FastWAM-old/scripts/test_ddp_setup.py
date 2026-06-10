#!/usr/bin/env python3
"""
测试DDP分布式训练环境初始化
"""

import os
import torch
import torch.distributed as dist


def test_ddp():
    """测试DDP初始化"""
    # 检查是否在torchrun环境中
    use_torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ

    if use_torchrun:
        rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        print(f"[Rank {rank}] 检测到torchrun环境")
        print(f"[Rank {rank}] RANK={rank}, WORLD_SIZE={world_size}, LOCAL_RANK={local_rank}")

        # 初始化分布式
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device(f"cuda:{local_rank}")

        print(f"[Rank {rank}] 成功初始化NCCL，使用设备 {device}")

        # 测试同步
        if dist.is_initialized():
            tensor = torch.tensor([rank]).to(device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            print(f"[Rank {rank}] AllReduce测试成功: rank总和={tensor.item()}, 期望={world_size*(world_size-1)//2}")

        # 清理
        dist.destroy_process_group()
        if rank == 0:
            print("DDP测试成功完成！")
    else:
        print("未检测到torchrun环境，请使用 torchrun 启动此脚本")
        print("示例: torchrun --nproc_per_node=2 test_ddp_setup.py")


if __name__ == "__main__":
    test_ddp()
