#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for `depth.model`: the named stereo models and how a profile selects one."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from foundationpose_perception_pipeline.config import ConfigError, depth_model_choices, load_settings
from foundationpose_perception_pipeline.inference.models import (
    DEFAULT_STEREO_MODEL,
    STEREO_MODEL,
    STEREO_MODELS,
    ModelPaths,
    stereo_model_named,
    stereo_model_stem,
)

PROFILE = """dataset:
  name: unit_test
  root: datasets
{overrides}"""


class StereoModelChoiceTest(unittest.TestCase):
    def _settings(self, overrides: str = ""):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.yaml"
            path.write_text(PROFILE.format(overrides=overrides))
            return load_settings(str(path), "unit_test")

    def test_default_is_foundation_stereo(self) -> None:
        self.assertEqual(DEFAULT_STEREO_MODEL, "foundation_stereo")
        self.assertEqual(stereo_model_stem(), STEREO_MODEL)
        self.assertEqual(stereo_model_stem(None), "deployable_foundation_stereo_s_dynamic_v2.0")
        self.assertEqual(self._settings().depth.model, "foundation_stereo")

    def test_fast_foundation_stereo_is_a_choice(self) -> None:
        self.assertEqual(depth_model_choices(), tuple(STEREO_MODELS))
        self.assertIn("fast_foundation_stereo", depth_model_choices())
        self.assertEqual(stereo_model_stem("fast_foundation_stereo"), "c_fast_foundationstereo_bp2_dynbatch_dynhw")

    def test_profile_override_selects_the_model(self) -> None:
        settings = self._settings("overrides:\n  depth:\n    model: fast_foundation_stereo\n")
        self.assertEqual(settings.depth.model, "fast_foundation_stereo")
        self.assertIsNone(settings.depth.engine)

    def test_unknown_model_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            stereo_model_stem("faster_stereo")
        # A profile's bad value is reported with the file it came from, as every other setting's is.
        with self.assertRaisesRegex(ConfigError, "depth.model must be one of"):
            self._settings("overrides:\n  depth:\n    model: faster_stereo\n")

    def test_named_model_resolves_under_the_models_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = ModelPaths.configured(directory)
            for name, stem in STEREO_MODELS.items():
                resolved = paths.preferred(stereo_model_stem(name))
                self.assertEqual(resolved, Path(directory).resolve() / f"{stem}.onnx")
                self.assertEqual(stereo_model_named(resolved), name)

    def test_a_cached_plan_is_named_after_its_source(self) -> None:
        plan = Path("/models/engine_cache/c_fast_foundationstereo_bp2_dynbatch_dynhw__8b7bd015a8fedc9314ab.plan")
        self.assertEqual(stereo_model_named(plan), "fast_foundation_stereo")
        plan = Path("/models/engine_cache/deployable_foundation_stereo_s_dynamic_v2.0__8b7bd015a8fedc9314ab.plan")
        self.assertEqual(stereo_model_named(plan), "foundation_stereo")
        self.assertIsNone(stereo_model_named("/models/some_other_stereo.plan"))
        self.assertIsNone(stereo_model_named(None))


if __name__ == "__main__":
    unittest.main()
