#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for `Sam3TrtProcessor` (state lifetime, `_postprocess`) and `TRTEngine` helpers."""

from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from foundationpose_perception_pipeline.config import parse_cuda_device_id
from foundationpose_perception_pipeline.inference import trt as trt_mod
from foundationpose_perception_pipeline.inference.sam3.trt_processor import Sam3TrtProcessor
from foundationpose_perception_pipeline.inference.trt import (
    DeviceTensor,
    TRTEngine,
    _bf16_to_fp32,
    _fp32_to_bf16,
)


class _FakeEngine:
    """Mimics TRTEngine generation invalidation for borrowed `DeviceTensor` views."""

    def __init__(self, input_names: list[str], fn) -> None:
        self.input_names = input_names
        self._fn = fn
        self._generation = 0
        self.device_id = 0
        self.released = False
        self.last_feed: dict = {}

    def infer(self, feed: dict, *, device_outputs: bool = False) -> dict:
        self._generation += 1
        for val in feed.values():
            if isinstance(val, DeviceTensor):
                val.validate()
        self.last_feed = dict(feed)
        raw = self._fn(feed)
        if not device_outputs:
            return {k: np.array(v, copy=True) for k, v in raw.items()}
        return {
            k: DeviceTensor(ptr=1000 + idx, shape=v.shape, dtype=v.dtype, owner=self, generation=self._generation)
            for idx, (k, v) in enumerate(raw.items())
        }

    def release(self) -> None:
        self._generation += 1
        self.released = True


def _make_processor(threshold: float = 0.5) -> Sam3TrtProcessor:
    proc = object.__new__(Sam3TrtProcessor)
    proc.device_id = 0
    proc.resolution = 1008
    proc.device = "cuda"
    proc.confidence_threshold = threshold
    proc.tokenizer = SimpleNamespace(
        tokenize=lambda texts, context_length=32: np.full(
            (len(texts), context_length), ord(texts[0][0]), dtype=np.int64
        )
    )
    proc.v_engine = _FakeEngine(
        ["image"],
        lambda _f: {
            "feat0": np.zeros((1, 4, 8, 8), dtype=np.float32),
            "feat1": np.zeros((1, 4, 4, 4), dtype=np.float32),
            "feat2": np.zeros((1, 4, 2, 2), dtype=np.float32),
            "pos2": np.zeros((1, 4, 2, 2), dtype=np.float32),
        },
    )
    proc.t_engine = _FakeEngine(
        ["input_ids"],
        lambda f: {
            "lang_feat": np.full((32, 1, 4), float(f["input_ids"][0, 0]), dtype=np.float32),
            "lang_mask": np.zeros((1, 32), dtype=bool),
        },
    )

    def _decode_out(_f: dict) -> dict[str, np.ndarray]:
        return {
            "pred_boxes": np.array([[[0.5, 0.5, 0.4, 0.2]]], dtype=np.float32),
            "pred_logits": np.array([[4.0]], dtype=np.float32),
            "pred_masks": np.ones((1, 1, 8, 8), dtype=np.float32),
            "presence_logit": np.array([[4.0]], dtype=np.float32),
        }

    proc.d_engine = _FakeEngine(
        ["feat0", "feat1", "feat2", "pos2", "lang_feat", "lang_mask"],
        _decode_out,
    )
    proc.b_engine = _FakeEngine(
        ["feat0", "feat1", "feat2", "pos2", "lang_feat", "lang_mask", "prompt_boxes", "prompt_labels"],
        _decode_out,
    )
    return proc


class Sam3ProcessorTest(unittest.TestCase):
    def test_two_prompts_then_refine_first_preserves_first_text_features(self) -> None:
        proc = _make_processor(threshold=0.2)
        image = np.zeros((20, 40, 3), dtype=np.uint8)
        image_state = proc.set_image(image)

        state_a = proc.set_text_prompt("alpha", dict(image_state))
        state_b = proc.set_text_prompt("beta", dict(image_state))

        # Running prompt B must not expire or overwrite prompt A's text embeddings.
        refined_a = proc.add_geometric_prompt([0.5, 0.5, 0.2, 0.2], True, dict(state_a))
        self.assertEqual(len(refined_a["scores"]), 1)
        np.testing.assert_allclose(proc.b_engine.last_feed["lang_feat"], float(ord("a")))

        # Prompt B's state also remains valid and keeps its own text features.
        refined_b = proc.add_geometric_prompt([0.5, 0.5, 0.2, 0.2], True, dict(state_b))
        self.assertEqual(len(refined_b["scores"]), 1)
        np.testing.assert_allclose(proc.b_engine.last_feed["lang_feat"], float(ord("b")))

        # A new image still expires the previous image's borrowed vision features.
        proc.set_image(image)
        with self.assertRaises(ValueError):
            proc.add_geometric_prompt([0.5, 0.5, 0.2, 0.2], True, dict(state_a))

    def test_postprocess_filtering_boxes_and_masks(self) -> None:
        proc = _make_processor(threshold=0.5)
        mask_hi = np.full((4, 4), 2.0, dtype=np.float32)
        mask_hi[:, :2] = -2.0
        d_out = {
            "pred_boxes": np.array([[[0.5, 0.5, 0.4, 0.5], [0.2, 0.2, 0.1, 0.1]]], dtype=np.float32),
            "pred_logits": np.array([[5.0, -5.0]], dtype=np.float32),
            "pred_masks": np.stack([mask_hi, np.ones((4, 4), dtype=np.float32)])[None, ...],
            "presence_logit": np.array([[5.0]], dtype=np.float32),
        }
        boxes, scores, masks = proc._postprocess(d_out, height=100, width=200)
        self.assertEqual(boxes.shape, (1, 4))
        np.testing.assert_allclose(boxes[0], [60.0, 25.0, 140.0, 75.0], atol=1e-4)
        self.assertEqual(scores.shape, (1,))
        self.assertGreater(float(scores[0]), 0.98)
        self.assertEqual(masks.shape, (1, 100, 200))
        self.assertEqual(masks.dtype, bool)
        self.assertFalse(bool(masks[0, 50, 0]))
        self.assertTrue(bool(masks[0, 50, 199]))

        # Empty survivors path.
        d_out["pred_logits"] = np.array([[-10.0, -10.0]], dtype=np.float32)
        boxes_e, scores_e, masks_e = proc._postprocess(d_out, height=12, width=16)
        self.assertEqual(boxes_e.shape, (0, 4))
        self.assertEqual(scores_e.shape, (0,))
        self.assertEqual(masks_e.shape, (0, 12, 16))
        self.assertEqual(masks_e.dtype, bool)

    def test_postprocess_skips_top5_sort_when_info_disabled(self) -> None:
        proc = _make_processor(threshold=0.99)
        d_out = {
            "pred_boxes": np.zeros((1, 3, 4), dtype=np.float32),
            "pred_logits": np.array([[-1.0, 0.0, 1.0]], dtype=np.float32),
            "pred_masks": np.zeros((1, 3, 2, 2), dtype=np.float32),
            "presence_logit": np.array([[0.0]], dtype=np.float32),
        }
        sam_logger = logging.getLogger("foundationpose_perception_pipeline.inference.sam3.trt_processor")
        prev_level = sam_logger.level
        sam_logger.setLevel(logging.WARNING)
        try:
            with patch.object(np, "sort", side_effect=AssertionError("should not sort when INFO disabled")):
                proc._postprocess(d_out, height=4, width=4)
        finally:
            sam_logger.setLevel(prev_level)

    def test_constructor_validation_and_device_parsing(self) -> None:
        self.assertEqual(parse_cuda_device_id("cuda"), 0)
        self.assertEqual(parse_cuda_device_id("cuda:3"), 3)
        for bad in ("cpu", "cuda:", "cuda:-1", "cuda:abc"):
            with self.assertRaises(ValueError):
                parse_cuda_device_id(bad)
        with self.assertRaises(ValueError):
            Sam3TrtProcessor(resolution=512)
        with self.assertRaises(ValueError):
            Sam3TrtProcessor(device="cpu")


class TrtHelpersTest(unittest.TestCase):
    def test_bf16_roundtrip_and_special_values(self) -> None:
        vals = np.array([0.0, -0.0, 1.0, -3.5, np.inf, -np.inf, np.nan, 1.0 + 2**-8], dtype=np.float32)
        bits = _fp32_to_bf16(vals)
        self.assertEqual(bits.dtype, np.uint16)
        back = _bf16_to_fp32(bits)
        self.assertEqual(back.dtype, np.float32)
        np.testing.assert_allclose(back[:4], vals[:4], rtol=0, atol=0)
        self.assertTrue(np.isposinf(back[4]))
        self.assertTrue(np.isneginf(back[5]))
        self.assertTrue(np.isnan(back[6]))
        # Tie-to-even: 1.0 + 2^-8 has LSB=0 in bf16 so it rounds down to 1.0.
        self.assertEqual(float(back[7]), 1.0)

    def test_release_frees_remaining_resources_on_cuda_error(self) -> None:
        eng = object.__new__(TRTEngine)
        eng.device_id = 0
        eng._generation = 1
        eng._buffers = {"a": (101, 16), "b": (202, 16)}
        eng.stream = 999
        eng.context = object()
        eng.engine = object()
        eng._runtime = object()

        freed: list[int] = []
        destroyed: list[int] = []
        ok = trt_mod.cudart.cudaError_t.cudaSuccess
        err = trt_mod.cudart.cudaError_t.cudaErrorInvalidValue

        def fake_free(ptr: int) -> tuple:
            freed.append(ptr)
            return (err,) if ptr == 101 else (ok,)

        def fake_destroy(stream: int) -> tuple:
            destroyed.append(stream)
            return (ok,)

        with (
            patch.object(trt_mod.cudart, "cudaSetDevice", return_value=(ok,)),
            patch.object(trt_mod.cudart, "cudaFree", side_effect=fake_free),
            patch.object(trt_mod.cudart, "cudaStreamDestroy", side_effect=fake_destroy),
            self.assertRaises(RuntimeError),
        ):
            eng.release()

        self.assertEqual(freed, [101, 202])
        self.assertEqual(destroyed, [999])
        self.assertEqual(eng._buffers, {})
        self.assertEqual(eng.stream, 0)
        self.assertIsNone(eng.context)
        self.assertIsNone(eng.engine)
        self.assertIsNone(eng._runtime)


if __name__ == "__main__":
    unittest.main()
