from contextlib import nullcontext
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
# import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

@dataclass
class Runtime:
    distributed: bool
    # amd: bool 
    # maybe ^ at some point we need to move to MI type chips
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    log: Any = field(default=None, init=False, repr=False)

    @property 
    def is_master(self):
        return self.rank == 0 

    @classmethod
    def init(cls, backend = "nccl"):
        world_size = int(os.environ.get("WORLD_SIZE", "1")) # torchlog
        distributed = world_size > 1
        if distributed:
            local_rank = int(os.environ.get("LOCAL_RANK", os.environ["RANK"]))
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend)
            return cls(distributed = True, rank = dist.get_rank(), local_rank=local_rank, world_size = dist.get_world_size(), device=torch.device("cuda", local_rank))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            raise RuntimeError("please save your poor CPU, train on a GPU")
        return cls(distributed=False, rank=0, local_rank=local_rank, world_size=1, device=device)

    # here we are training dense models with size << 280 GB, so we will do DDP only
    # many other libraries, e.g. torchtitan/olmo have a lot of support for FSDP
    # however, we only need ddp so things are pretty simple
    def ddp(self, model, **ddp_kwargs: Any):
        if not self.distributed:
            return model
        return DDP(model, device_ids=[self.local_rank], **ddp_kwargs)
    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.log is not None:
            self.log.finish()
        if dist.is_initialized():
            dist.destroy_process_group()
    
    def barrier(self):
        # distributed barrier
        if self.distributed:
            dist.barrier()


    
    def sync_context(self, model, sync: bool = True):
        if self.distributed and not sync and isinstance(model, DDP):
            return model.no_sync() # accumulate the gradients locally
        return nullcontext()
    
    def all_reduce_mean(self, tensor):
        if self.distributed:
            dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
        return tensor

    # default to wandb
    def init_logger(self, project_name=None, config=None, **wandb_kwargs):
        if not self.is_master or os.environ.get("WANDB_MODE", "").lower() == "disabled":
            return None
        # existing wandb instance
        if self.log is not None:
            if config:
                self.log.config.update(config)
            return self.log
        import wandb

        self.log = wandb.init(project=project_name, config=config, **wandb_kwargs)
        return self.log

    def log(self, metrics=None, step=None):
        if not self.is_master:
            return
        data = {**(metrics or {})}
        if self.log is not None:
            self.log.log(data, step=step)

    def save_checkpoint(self, save_dir, step, raw_model, optimizers=None, loader=None, **extra):
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)
        if self.is_master:
            model = raw_model.module if isinstance(raw_model, DDP) else raw_model
            ckpt = {"step": step, "model": model.state_dict(), **extra}
            if isinstance(optimizers, torch.optim.Optimizer):
                ckpt["optimizer"] = optimizers.state_dict()
            elif optimizers:
                ckpt.update({name: opt.state_dict() for name, opt in optimizers.items()})
            torch.save(ckpt, path / f"step_{step:07d}.pt")
        if loader is not None:
            torch.save(loader.state_dict(), path / f"step_{step:07d}_dl_rank{self.rank}.pt")
        self.barrier()