#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for stereo `fit_to_model`, `disparity_to_depth_m`, and `ShapeProfile`."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from foundationpose_perception_pipeline.inference.stereo.build import ShapeProfile, model_shape_for_rectified
from foundationpose_perception_pipeline.inference.stereo.depth import disparity_to_depth_m, fit_to_model


class StereoFitTest(unittest.TestCase):
    def test_dynamic_engine_passes_through(self) -> None:
        img = np.arange(30 * 40 * 3, dtype=np.uint8).reshape(30, 40, 3)
        fitted = fit_to_model(SimpleNamespace(fixed_hw=None), img, img)
        self.assertEqual(fitted.width_scale, 1.0)
        self.assertEqual((fitted.content_height, fitted.content_width), (30, 40))
        self.assertIs(fitted.left, img)

    def test_exact_match_passes_through(self) -> None:
        img = np.zeros((480, 800, 3), dtype=np.uint8)
        fitted = fit_to_model(SimpleNamespace(fixed_hw=(480, 800)), img, img)
        self.assertEqual(fitted.width_scale, 1.0)
        self.assertEqual((fitted.content_height, fitted.content_width), (480, 800))

    def test_scale_and_replicate_pad_bottom(self) -> None:
        left = np.zeros((900, 1600, 3), dtype=np.uint8)
        left[-1, :, :] = 200
        right = left.copy()
        fitted = fit_to_model(SimpleNamespace(fixed_hw=(480, 800)), left, right)
        self.assertAlmostEqual(fitted.width_scale, 0.5)
        self.assertEqual(fitted.left.shape, (480, 800, 3))
        self.assertEqual(fitted.content_height, 450)
        self.assertEqual(fitted.content_width, 800)
        # Replicate-padded rows match the final content row.
        np.testing.assert_array_equal(fitted.left[450], fitted.left[449])
        np.testing.assert_array_equal(fitted.left[479], fitted.left[449])

    def test_excess_height_crops_bottom_with_warning(self) -> None:
        left = np.zeros((600, 800, 3), dtype=np.uint8)
        left[0, :, :] = 42
        left[599, :, :] = 99
        with self.assertLogs("foundationpose_perception_pipeline.inference.stereo.depth", level="WARNING") as logs:
            fitted = fit_to_model(SimpleNamespace(fixed_hw=(480, 800)), left, left)
        self.assertEqual(fitted.left.shape, (480, 800, 3))
        self.assertEqual(fitted.content_height, 480)
        self.assertEqual(int(fitted.left[0, 0, 0]), 42)
        self.assertTrue(any("120 pixels cropped" in msg for msg in logs.output))

    def test_model_shape_for_rectified_and_profile_validation(self) -> None:
        self.assertEqual(model_shape_for_rectified(540, 720), (576, 736))
        self.assertEqual(model_shape_for_rectified(2178, 3860, max_width=800), (480, 800))
        ShapeProfile.static(480, 800).validate()
        with self.assertRaises(ValueError):
            ShapeProfile.static(470, 800).validate()
        with self.assertRaises(ValueError):
            ShapeProfile((512, 800), (480, 800), (512, 800)).validate()

    def test_disparity_to_depth_masks_non_positive(self) -> None:
        disp = np.array([[100.0, 0.0], [-5.0, np.nan]], dtype=np.float32)
        depth = disparity_to_depth_m(disp, focal_px=500.0, baseline_m=0.2)
        self.assertAlmostEqual(float(depth[0, 0]), 1.0, places=5)
        self.assertTrue(np.isnan(depth[0, 1]))
        self.assertTrue(np.isnan(depth[1, 0]))
        self.assertTrue(np.isnan(depth[1, 1]))


if __name__ == "__main__":
    unittest.main()
