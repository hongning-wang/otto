import math
import random

import torch
from torch.utils.data import IterableDataset


class DocumentByteWindows(IterableDataset):
    """Stream full UTF-8 windows from documents with a string 'text' field.

    Incomplete document tails are skipped.
    Use num_workers=0 unless the source partitions documents across workers.
    """

    def __init__(self, documents, seq_length):
        if seq_length < 1:
            raise ValueError("seq_length must be positive")
        self.documents = documents
        self.seq_length = seq_length

    def __iter__(self):
        length = self.seq_length
        for document in self.documents:
            data = document["text"].encode("utf-8")
            # The last target of one window is the first input of the next.
            for start in range(0, len(data) - length, length):
                window = data[start : start + length + 1]
                yield torch.tensor(list(window), dtype=torch.long)


def mix_windows(windows_by_source, weights, seed):
    """Yield (source, window) pairs until the next draw selects an exhausted source.

    Supply a relative weight for each source. Replay requires the same seed,
    source order, and fresh inputs with the same windows.
    """
    if not windows_by_source or windows_by_source.keys() != weights.keys():
        raise ValueError("provide at least one source and a weight for each source")

    sources = tuple(windows_by_source)
    source_weights = [weights[source] for source in sources]
    if any(weight < 0 or not math.isfinite(weight) for weight in source_weights):
        raise ValueError("source weights must be finite and nonnegative")

    iterators = {source: iter(windows_by_source[source]) for source in sources}
    rng = random.Random(seed)
    while True:
        (source,) = rng.choices(sources, weights=source_weights)
        try:
            window = next(iterators[source])
        except StopIteration:
            return
        yield source, window
