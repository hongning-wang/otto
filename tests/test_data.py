import unittest

import torch
from torch.utils.data import DataLoader

from otto.data import DocumentByteWindows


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
