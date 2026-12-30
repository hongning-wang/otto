import math
import random
from itertools import batched, islice

import torch
from torch.utils.data import DataLoader, IterableDataset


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
            # One-byte overlap for next-byte targets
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
            # First exhaustion, no reweighting
            return
        yield source, window


def stream_text_records(source):
    """Stream source, id and text for a named Hugging Face dataset specification."""
    from datasets import load_dataset

    options = dict(source)
    label = options.pop("source")
    for row in load_dataset(**options, streaming=True):
        yield {"source": label, "id": row.get("id"), "text": row["text"]}


def split_documents(records, document_cap, held_out_texts, seed):
    """Reserve held_out_texts distinct texts from the first document_cap records.

    Shuffle with seed before selecting texts. Hold out every copy of a selected text.
    """
    if not 0 < held_out_texts < document_cap:
        raise ValueError("held_out_texts must be positive and smaller than document_cap")
    rows = list(islice(records, document_cap))
    random.Random(seed).shuffle(rows)
    held_text = set()
    for row in rows:
        held_text.add(row["text"])
        if len(held_text) == held_out_texts:
            break
    if len(held_text) < held_out_texts:
        raise ValueError("source has too few distinct held-out texts")
    train, held = [], []
    for row in rows:
        (held if row["text"] in held_text else train).append(row)
    if not train:
        raise ValueError("source has no training documents after splitting")
    return train, held


def batch_documents(records_by_source, settings):
    """Return full source-tagged training batches and a repeatable evaluation loader."""
    length = settings["seq_length"]
    size = settings["batch_size"]
    if size < 1:
        raise ValueError("batch_size must be positive")
    training, evaluation = {}, []
    train_text = set()
    for source, records in records_by_source.items():
        train, held = split_documents(
            records, settings["document_cap"], settings["held_out_texts"], settings["seed"]
        )
        train_text.update(row["text"] for row in train)
        training[source] = DocumentByteWindows(train, length)
        evaluation.extend(held)
    # Exact train/eval overlap across sources
    if any(row["text"] in train_text for row in evaluation):
        raise ValueError("exact text overlaps training and evaluation across sources")

    held_windows = DocumentByteWindows(evaluation, length)
    # Fresh iterator for the probe
    if next(iter(held_windows), None) is None:
        raise ValueError("held-out documents do not yield any full windows")

    mixed = mix_windows(training, settings["weights"], settings["seed"])

    def train_batches():
        for group in batched(mixed, size):
            # Full training batches only
            if len(group) == size:
                sources, windows = zip(*group)
                yield sources, torch.stack(windows)

    return train_batches(), DataLoader(held_windows, batch_size=size)


def load_byte_batches(settings):
    """Return mixed (sources, raw) training batches and ordered held-out raw batches.

    Settings schema: configs/data.json.

    Each pass over the held-out loader includes every full window, even when
    the last batch is smaller than batch_size.
    On each raw byte tensor, use raw[:, :-1] for inputs and raw[:, 1:] for targets.
    """
    records = {
        name: stream_text_records({"source": name, **spec})
        for name, spec in settings["sources"].items()
    }
    return batch_documents(records, settings)
