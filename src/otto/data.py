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
