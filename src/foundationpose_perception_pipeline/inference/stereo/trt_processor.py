#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT disparity processor for FoundationStereo and Fast-FoundationStereo exports.

The two models share an interface -- the same tensor names, the same ImageNet normalisation, the same
multiple-of-32 input -- so one processor runs either. Which one is a property of the model file.
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import cv2
import numpy as np

from foundationpose_perception_pipeline.inference.models import (
    ModelPaths,
    stereo_model_named,
    stereo_model_stem,
)
from foundationpose_perception_pipeline.inference.trt import TRTEngine

DEFAULT_STEREO_MAX_WIDTH: int = 800
DEFAULT_DEVICE_ID: int = 0
DIVISIBILITY: int = 32
UINT8_MAX: float = 255.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

logger = logging.getLogger(__name__)


def normalize_for_model(image: np.ndarray) -> np.ndarray:
    """Scale an RGB image to [0,1] and apply ImageNet statistics."""
    return (image.astype(np.float32) / UINT8_MAX - IMAGENET_MEAN) / IMAGENET_STD


# -----------------------------------------------------------------------------
# FoundationStereo TensorRT Processor
# -----------------------------------------------------------------------------
class FoundationStereoTrtProcessor:
    """Pure TensorRT stereo inferencer with deterministic model paths.

    `model_path` names the file to run. Without one, `model` names the stereo model
    (`foundation_stereo` or `fast_foundation_stereo`, see `inference/models.py`) whose export is
    looked up under `models_dir`.
    """

    def __init__(
        self,
        model_path: Path | str | None = None,
        max_width: int = DEFAULT_STEREO_MAX_WIDTH,
        fixed_height: int | None = None,
        device_id: int = DEFAULT_DEVICE_ID,
        models_dir: Path | str | None = None,
        model: str | None = None,
    ):
        self.models_dir = ModelPaths.configured(models_dir).root
        self.model_path = (
            Path(model_path).expanduser().resolve() if model_path is not None
            else ModelPaths(self.models_dir).preferred(stereo_model_stem(model))
        )
        # Which named model this is, for the depth metadata: read off the file, so that an explicit
        # path is reported as what it is and not as what `model` happened to say.
        self.model_name = stereo_model_named(self.model_path)
        self.engine_path = self.model_path
        self.engine = None
        self._input_shape = None
        self.max_width = max_width
        self.fixed_height = fixed_height
        self.device_id = device_id
        self.fixed_hw = (fixed_height, max_width) if fixed_height is not None else None
        if self.model_path.suffix.lower() != ".onnx":
            self.engine = TRTEngine(self.engine_path, device_id=device_id, models_dir=self.models_dir)
            shape = tuple(self.engine.engine.get_tensor_shape("left_image"))
            if any(dim < 0 for dim in shape):
                minimum, _, maximum = self.engine.engine.get_tensor_profile_shape("left_image", 0)
                self.fixed_hw = tuple(minimum[-2:]) if tuple(minimum) == tuple(maximum) else None
            else:
                self.fixed_hw = tuple(shape[-2:])

    def infer_disparity(self, left_rgb: np.ndarray, right_rgb: np.ndarray, pre_shift_px: int = 0) -> np.ndarray:
        if left_rgb.shape != right_rgb.shape:
            raise ValueError(f"Rectified pair shape mismatch: {left_rgb.shape} vs {right_rgb.shape}")
        if not 0 <= pre_shift_px < right_rgb.shape[1]:
            raise ValueError(f"pre_shift_px must be within the image width, got {pre_shift_px}")

        if pre_shift_px:
            shifted = np.empty_like(right_rgb)
            shifted[:, pre_shift_px:] = right_rgb[:, : right_rgb.shape[1] - pre_shift_px]
            shifted[:, :pre_shift_px] = right_rgb[:, :1]
            right_rgb = shifted

        orig_h, orig_w = left_rgb.shape[:2]
        pad_h, pad_w = (-orig_h) % DIVISIBILITY, (-orig_w) % DIVISIBILITY
        if pad_h or pad_w:
            left_rgb = cv2.copyMakeBorder(left_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            right_rgb = cv2.copyMakeBorder(right_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

        norm_l = normalize_for_model(left_rgb)
        norm_r = normalize_for_model(right_rgb)

        tensor_l = np.ascontiguousarray(np.transpose(norm_l, (2, 0, 1))[None, ...], dtype=np.float32)
        tensor_r = np.ascontiguousarray(np.transpose(norm_r, (2, 0, 1))[None, ...], dtype=np.float32)

        feed = {"left_image": tensor_l, "right_image": tensor_r}
        if self.model_path.suffix.lower() == ".onnx" and self._input_shape != tensor_l.shape:
            if self.engine is not None:
                logger.warning(
                    "FoundationStereo input shape changed from %s to %s in ONNX mode; loading or "
                    "compiling a new static plan (may take several minutes on a cache miss). "
                    "For multi-rig datasets, prebuild a dynamic plan with "
                    "`tools/build_stereo_engine.py --min HxW --opt HxW --max HxW`.",
                    self._input_shape,
                    tensor_l.shape,
                )
                self.engine.release()
                self.engine = None
            else:
                logger.info(
                    "Preparing static FoundationStereo TensorRT plan for %s at shape %s "
                    "(first run on this shape compiles the engine and may take several minutes).",
                    self.model_path.name,
                    tensor_l.shape,
                )
            self.engine = TRTEngine(
                self.model_path,
                input_shapes={name: value.shape for name, value in feed.items()},
                device_id=self.device_id,
                models_dir=self.models_dir,
            )
            self.engine_path = self.engine.engine_path
            self._input_shape = tensor_l.shape
        out = self.engine.infer(feed)
        disparity = out["disparity"].reshape(left_rgb.shape[:2])[:orig_h, :orig_w]

        if pre_shift_px:
            disparity = disparity + pre_shift_px

        return disparity

    def release(self) -> None:
        if self.engine is not None:
            self.engine.release()
            self.engine = None
        self._input_shape = None


_LOADED_ENGINES: list[FoundationStereoTrtProcessor] = []


def load_engine(
    engine_path: Path | str | None = None,
    max_width: int = DEFAULT_STEREO_MAX_WIDTH,
    fixed_height: int | None = None,
    device_id: int = DEFAULT_DEVICE_ID,
    models_dir: Path | str | None = None,
    model: str | None = None,
) -> FoundationStereoTrtProcessor:
    """Load or reuse a stereo TensorRT processor.

    `engine_path` wins when given. Otherwise `model` names the stereo model to look up under
    `models_dir` (default: FoundationStereo).
    """
    resolved_models_dir = ModelPaths.configured(models_dir).root
    path = (
        Path(engine_path).expanduser().resolve() if engine_path is not None
        else ModelPaths(resolved_models_dir).preferred(stereo_model_stem(model))
    )
    for eng in _LOADED_ENGINES:
        if (
            eng.model_path == path
            and eng.max_width == max_width
            and eng.fixed_height == fixed_height
            and eng.device_id == device_id
            and eng.models_dir == resolved_models_dir
        ):
            return eng
    proc = FoundationStereoTrtProcessor(
        model_path=path,
        max_width=max_width,
        fixed_height=fixed_height,
        device_id=device_id,
        models_dir=resolved_models_dir,
    )
    _LOADED_ENGINES.append(proc)
    return proc


def release_engines() -> None:
    """Free device memory for all loaded stereo engines."""
    for eng in _LOADED_ENGINES:
        eng.release()
    _LOADED_ENGINES.clear()
    gc.collect()


__all__ = [
    "DEFAULT_STEREO_MAX_WIDTH",
    "FoundationStereoTrtProcessor",
    "load_engine",
    "normalize_for_model",
    "release_engines",
]
