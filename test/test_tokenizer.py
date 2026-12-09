#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Golden and synthetic tests for `Sam3TextTokenizer`.

Runs without a GPU via ``PYTHONPATH=src python -m unittest discover -s test``.
The upstream golden tests compare exact 32-token id arrays captured from
``facebookresearch/sam3 @ 96914d2425f90a64f45ca977c2b5165418099543``
(``sam3.model.tokenizer_ve.SimpleTokenizer``) whenever ``bpe_simple_vocab_16e6.txt.gz``
is available under the configured model directory.
"""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from foundationpose_perception_pipeline.config import models_dir_default
from foundationpose_perception_pipeline.inference.sam3.tokenizer import (
    BPE_VOCAB_FILENAME,
    DEFAULT_CONTEXT_LENGTH,
    Sam3TextTokenizer,
)

# Captured from facebookresearch/sam3 @ 96914d2425f90a64f45ca977c2b5165418099543
# SimpleTokenizer(bpe_path=...)(texts, context_length=32).
# Stored as non-zero prefixes plus trailing zeros up to 32 tokens.
UPSTREAM_GOLDENS_PREFIX: dict[str, list[int]] = {
    "": [49406, 49407],
    "metal cylinder": [49406, 4044, 22092, 49407],
    "white metal hinge bracket": [49406, 1579, 4044, 71, 7071, 14780, 49407],
    "!": [49406, 256, 49407],
    "! hello !": [49406, 256, 3306, 256, 49407],
    "a!b": [49406, 320, 256, 321, 49407],
    "AT&amp;T &lt;bracket&gt;": [49406, 536, 261, 339, 283, 14780, 285, 49407],
    "AT&amp;amp;T double-escaped": [49406, 536, 261, 339, 3200, 268, 18707, 49407],
    "caf\u00c3\u00a9 \u00e2\u20ac\u2122 mojibake": [49406, 15304, 262, 617, 3252, 11878, 49407],
    "   multiple   spaces\t\nand\nlines  ": [49406, 6470, 9006, 537, 3418, 49407],
    "It's a 25x50x76mm part's face, won't bend!": [
        49406, 585, 568, 320, 273, 276, 343, 276, 271, 343, 278, 277,
        2848, 1551, 568, 1710, 267, 1749, 713, 13332, 256, 49407,
    ],
    "UPPERCASE and MiXeD CaSe": [49406, 22465, 2068, 537, 6780, 2068, 49407],
    (
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty twentyone twentytwo twentythree "
        "twentyfour twentyfive twentysix twentyseven twentyeight twentynine thirty thirtyone "
        "thirtytwo thirtythree thirtyfour thirtyfive"
    ): [
        49406, 637, 1237, 2097, 2721, 3127, 4093, 5757, 7910, 7330, 2581, 17795,
        19694, 34209, 46255, 29504, 28677, 19337, 49316, 16213, 4697, 13016, 27027,
        88, 637, 27027, 88, 1237, 27027, 88, 2097, 49407,
    ],
    "visual": [49406, 7195, 49407],
}


def _pad32(prefix: list[int]) -> list[int]:
    assert len(prefix) <= DEFAULT_CONTEXT_LENGTH
    return prefix + [0] * (DEFAULT_CONTEXT_LENGTH - len(prefix))


def _write_mini_vocab(directory: Path, merges: list[str]) -> Path:
    path = directory / BPE_VOCAB_FILENAME
    body = "\n".join(["#version: 0.2", *merges]) + "\n"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(body)
    return path


class SyntheticTokenizerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.vocab = _write_mini_vocab(Path(self._tmp.name), ["a b", "ab c</w>"])
        self.tokenizer = Sam3TextTokenizer(self.vocab)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_html_double_unescape_and_mojibake(self) -> None:
        unescaped = self.tokenizer.tokenize("AT&amp;amp;T &lt;x&gt;")
        plain = self.tokenizer.tokenize("at&t <x>")
        np.testing.assert_array_equal(unescaped, plain)

        repaired = self.tokenizer.tokenize("caf\u00c3\u00a9 \u00e2\u20ac\u2122")
        clean = self.tokenizer.tokenize("caf\u00e9 \u2019")
        np.testing.assert_array_equal(repaired, clean)

    def test_exclamation_id_zero_vs_end_of_word(self) -> None:
        # Standalone '!' gets the end-of-word token '!</w>' (id 256), while leading '!' in a
        # multi-punctuation run '!#' emits raw '!' (id 0), matching upstream CLIP/SAM3 vocab layout
        # (note SAM3's text encoder builds its padding mask with `input_ids == 0`).
        self.assertEqual(self.tokenizer.encoder["!"], 0)
        self.assertEqual(self.tokenizer.encoder["!</w>"], 256)
        single = self.tokenizer.tokenize("!")[0].tolist()
        self.assertEqual(single[:3], [self.tokenizer.sot_token_id, 256, self.tokenizer.eot_token_id])
        pair = self.tokenizer.tokenize("!#")[0].tolist()
        self.assertEqual(pair[0], self.tokenizer.sot_token_id)
        self.assertEqual(pair[1], 0)
        self.assertEqual(pair[3], self.tokenizer.eot_token_id)

    def test_truncation_at_32_tokens_preserves_eot(self) -> None:
        long_prompt = " ".join(f"w{i}" for i in range(40))
        out = self.tokenizer.tokenize(long_prompt)
        self.assertEqual(out.shape, (1, DEFAULT_CONTEXT_LENGTH))
        self.assertEqual(out.dtype, np.int64)
        self.assertEqual(int(out[0, 0]), self.tokenizer.sot_token_id)
        self.assertEqual(int(out[0, -1]), self.tokenizer.eot_token_id)

    def test_bpe_merge_and_batch_output(self) -> None:
        merged_id = self.tokenizer.encoder["abc</w>"]
        out = self.tokenizer.tokenize(["abc", "  ABC\t\n"])
        self.assertEqual(out.shape, (2, DEFAULT_CONTEXT_LENGTH))
        self.assertEqual(out[0, :3].tolist(), [self.tokenizer.sot_token_id, merged_id, self.tokenizer.eot_token_id])
        np.testing.assert_array_equal(out[0], out[1])


class UpstreamGoldenTokenizerTest(unittest.TestCase):
    def test_matches_upstream_sam3_goldens(self) -> None:
        vocab = models_dir_default() / BPE_VOCAB_FILENAME
        if not vocab.is_file():
            self.skipTest(f"{vocab} not present (separately obtained SAM3 artifact)")
        tokenizer = Sam3TextTokenizer(vocab)
        for prompt, prefix in UPSTREAM_GOLDENS_PREFIX.items():
            with self.subTest(prompt=prompt):
                got = tokenizer.tokenize([prompt], context_length=DEFAULT_CONTEXT_LENGTH)
                self.assertEqual(got.dtype, np.int64)
                self.assertEqual(got.shape, (1, DEFAULT_CONTEXT_LENGTH))
                self.assertEqual(got[0].tolist(), _pad32(prefix))


if __name__ == "__main__":
    unittest.main()
