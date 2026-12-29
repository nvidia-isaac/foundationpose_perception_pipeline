#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic model locations: ONNX sources beside an engine_cache directory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from foundationpose_perception_pipeline.config import models_dir_default

STEREO_MODELS = {
    # NGC `nvidia/tao/foundationstereo:deployable_foundation_stereo_s_dynamic_v2.0`.
    "foundation_stereo": "deployable_foundation_stereo_s_dynamic_v2.0",
    # Hugging Face `nvidia/c-fast-foundationstereo`, `onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx`.
    "fast_foundation_stereo": "c_fast_foundationstereo_bp2_dynbatch_dynhw",
}
"""The stereo models `depth.model` can name, and the ONNX file stem each is looked up by under `models_dir`.

Both are dynamic exports with the same interface -- `left_image` and `right_image` in, ImageNet-normalised,
and `disparity` out -- and the same 416 px disparity search range, which is why one processor runs either
and why nothing downstream of the engine has to know which one it was.
"""
DEFAULT_STEREO_MODEL = "foundation_stereo"
STEREO_MODEL = STEREO_MODELS[DEFAULT_STEREO_MODEL]


def stereo_model_stem(model: str | None = None) -> str:
    """The ONNX file stem of a named stereo model; None means the default one."""
    name = DEFAULT_STEREO_MODEL if model is None else model
    if name not in STEREO_MODELS:
        raise ValueError(f"depth model must be one of {', '.join(STEREO_MODELS)}, got {name!r}")
    return STEREO_MODELS[name]


def stereo_model_named(path: Path | str | None) -> str | None:
    """Which named stereo model a model file is, judged by its file name; None if it is neither.

    A plan in the shared cache keeps its source's stem as a prefix, so this answers for both.
    """
    if path is None:
        return None
    stem = Path(path).name
    for name, model_stem in STEREO_MODELS.items():
        if stem.startswith(model_stem):
            return name
    return None
SAM3_MODELS = {
    "vision": "sam3_vision_encoder",
    "text": "sam3_text_encoder",
    "decoder": "sam3_mask_decoder",
    "box_decoder": "sam3_box_decoder",
}


@dataclass(frozen=True)
class ModelPaths:
    """Use an explicit directory, ``$PERCEPTION_PIPELINE_MODELS_DIR``, or ``defaults.yaml``'s ``models_dir``.

    Entry points should resolve a profile's ``models_dir`` once and pass it explicitly; calling
    ``configured(None)`` falls back to ``models_dir_default()`` without reading ``sys.argv``.

    Named plans are user-supplied overrides. Automatically built plans live in the
    same cache directory with a fingerprint suffix; there is no directory search.
    """

    root: Path

    @classmethod
    def configured(cls, root: Path | str | None = None) -> ModelPaths:
        return cls(Path(root).expanduser().resolve() if root is not None else models_dir_default())

    @property
    def engine_cache(self) -> Path:
        return self.root / "engine_cache"

    def onnx(self, name: str) -> Path:
        return self.root / f"{name}.onnx"

    def engine(self, name: str) -> Path:
        return self.engine_cache / f"{name}.plan"

    def preferred(self, name: str) -> Path:
        """Return the best artifact available for `name`, in precedence order.

        1. `{name}.plan`, a user-supplied override.
        2. The ONNX source, which `TRTEngine` resolves through `build_cached_engine`: that
           computes the cache key and reuses the matching fingerprinted plan or builds one.
        """
        engine = self.engine(name)
        if engine.is_file():
            return engine
        return self.onnx(name)
