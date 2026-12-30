import unittest

import torch
from torch.utils.data import DataLoader

from otto.data import DocumentByteWindows, mix_windows


class TestDocumentByteWindows(unittest.TestCase):
    def test_full_windows_stay_within_documents(self):
        documents = ({"text": text} for text in ["abcdefgh", "xyz", "ijkl"])
        windows = DocumentByteWindows(documents, seq_length=3)
        (batch,) = DataLoader(windows, batch_size=3)
        self.assertEqual(batch.dtype, torch.long)
        self.assertEqual(
            [bytes(row) for row in batch.tolist()], [b"abcd", b"defg", b"ijkl"]
        )

    def test_multibyte_character_across_windows(self):
        windows = DocumentByteWindows([{"text": "a€b"}], seq_length=2)
        # € encodes as E2 82 AC, so the windows share its middle byte.
        self.assertEqual(
            [bytes(w.tolist()) for w in windows], [b"a\xe2\x82", b"\x82\xacb"]
        )

    def test_nonpositive_length(self):
        for length in (0, -1):
            with self.assertRaises(ValueError):
                DocumentByteWindows([], seq_length=length)


class TestMixWindows(unittest.TestCase):
    def test_weighted_selection_replay_and_first_exhaustion(self):
        windows = {
            "a": DocumentByteWindows([{"text": "abcde"}], seq_length=1),
            "b": DocumentByteWindows([{"text": "vwxyz"}], seq_length=1),
        }

        def run(weights):
            return [
                (source, bytes(window.tolist()))
                for source, window in mix_windows(windows, weights, seed=1)
            ]

        # Each source has four windows. The next draw hits an exhausted source.
        for weights, expected_order in (
            ({"a": 1, "b": 3}, "abbbb"),
            ({"a": 3, "b": 1}, "abbaaa"),
            ({"a": 1, "b": 0}, "aaaa"),
            ({"a": 0, "b": 1}, "bbbb"),
        ):
            with self.subTest(weights=weights):
                expected_windows = {source: iter(windows[source]) for source in windows}
                expected = [
                    (source, bytes(next(expected_windows[source]).tolist()))
                    for source in expected_order
                ]
                first = run(weights)
                self.assertEqual(first, expected)
                self.assertEqual(run(weights), first)
