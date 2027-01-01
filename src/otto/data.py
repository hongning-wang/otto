import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import interleave_datasets, load_dataset
from datasets.distributed import split_dataset_by_node
from torchdata.stateful_dataloader import StatefulDataLoader


@dataclass
class DataConfig:
    # which, what ratios
    # ex: {(ds name, subset): ratio}
    sources: dict[str | tuple[str, str], float]
    # preprocess func, e.g. tokenization dedup etc.
    preprocess: Callable[[dict[str, list[str]]], dict[str, list[Any]]]
    batch_size: int
    split: str = "train"
    num_workers: int = 4
    stopping_strategy: str = "all_exhausted"
    seed: int = 0
    shuffle_buffer_size: int | None = None # shuffle in RAM


    @classmethod
    def from_json(cls, path: str | Path, preprocess: Callable[[dict[str, list[str]]], dict[str, list[Any]]]) -> "DataConfig":
        data = json.loads(Path(path).read_text())
        sources = {}
        splits = set()

        # parse configs/data.json format (sources + weights)
        for name, spec in data["sources"].items():
            key = (spec["path"], spec["name"]) if spec.get("name") else spec["path"]
            sources[key] = data["weights"][name]
            if "split" in spec:
                splits.add(spec["split"])

        split = splits.pop() if len(splits) == 1 else data.get("split", "train")
        return cls(sources=sources, preprocess=preprocess, batch_size=data["batch_size"], split=split, num_workers=data.get("num_workers", 4), stopping_strategy=data.get("stopping_strategy", "all_exhausted"), seed=data.get("seed", 0), shuffle_buffer_size=data.get("shuffle_buffer_size"))


# Stream in a predefined data ratio from HuggingFace. Pulled off the web
# Returns a StatefulDataLoader which plugs into a torch loop
# Store stateful data state, so can be resumed after expiration, preemption, etc.
class StreamingLoader:
    def __init__(self, config: DataConfig):
        self.config = config
        self.loader = self._build_loader()

    @classmethod
    def from_json(cls, path: str | Path, preprocess: Callable[[dict[str, list[str]]], dict[str, list[Any]]]) -> "StreamingLoader":
        return cls(DataConfig.from_json(path, preprocess))

    def _build_loader(self) -> StatefulDataLoader:
        total = sum(self.config.sources.values())
        if not math.isclose(total, 1.0):
            raise ValueError("ratios should sum to 1!")

        ratios = []
        ds_list = []
        # interleave_data
        token = os.environ.get("HF_TOKEN")
        for source, ratio in self.config.sources.items():
            path, subset = source if isinstance(source, tuple) else (source, None)
            ds = load_dataset(path, name=subset, split=self.config.split, streaming=True, token=token).select_columns(["text"])
            if self.config.shuffle_buffer_size is not None:
                ds = ds.shuffle(seed=self.config.seed, buffer_size=self.config.shuffle_buffer_size)
            # partition across devices
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                ds = split_dataset_by_node(ds, rank=torch.distributed.get_rank(), world_size=torch.distributed.get_world_size())
            ds_list.append(ds)
            ratios.append(ratio)

        # no need for custom window logic, this is fine
        stream = interleave_datasets(ds_list, probabilities=ratios, seed=self.config.seed, stopping_strategy=self.config.stopping_strategy)
        processed = stream.map(self.config.preprocess, batched=True, remove_columns=["text"]).with_format("torch")
        # no need for custom batch_size logic
        return StatefulDataLoader(processed, batch_size=self.config.batch_size, num_workers=self.config.num_workers, pin_memory=True, drop_last=True)

    # checkpointing
    def state_dict(self):
        return self.loader.state_dict()

    def load_state_dict(self, state_dict):
        self.loader.load_state_dict(state_dict)

    # plug into Train Loop
    def __iter__(self):
        return iter(self.loader)


# Pack UTF-8 documents into fixed (seq_length + 1) uint8 byte chunks for next-byte prediction
def pack_bytes(batch: dict[str, list[str]], seq_length: int, sep: bytes = b"\xff") -> dict[str, list[torch.Tensor]]:
    pass