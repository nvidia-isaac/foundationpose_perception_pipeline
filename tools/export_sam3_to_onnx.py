#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export batch-one SAM3 vision, text, text decoder and single-box decoder to ONNX.

Targets facebookresearch/sam3 revision 96914d2425f90a64f45ca977c2b5165418099543.
Calls the separately installed upstream SAM3 package (`forward_image`, text encoder, and
`forward_grounding`) with scoped zero-length short-circuit wrappers so TorchScript tracing skips
empty prompt branches without modifying upstream code. The two decoder graphs preserve the
distinct empty-prompt and one-box branches; no dynamic batching or unsupported FP16 conversion
is advertised.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from functools import partial, wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foundationpose_perception_pipeline.config import (
    CONFIG_ENV_VAR,
    add_config_argument,
    available_profiles,
    models_dir_default,
    preparse_config,
    settings_from_argv,
)

DEFAULT_OPSET_VERSION: int = 17
DEFAULT_SAM3_IMAGE_SIZE: int = 1008
DEFAULT_SAM3_CONTEXT_LENGTH: int = 32

VISION_NAMES = ["feat0", "feat1", "feat2", "pos2"]
TEXT_NAMES = ["lang_feat", "lang_mask"]
PREDICTION_NAMES = ["pred_boxes", "pred_logits", "pred_masks", "presence_logit"]


class Sam3VisionEncoderExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = model.backbone

    def forward(self, image):
        output = self.backbone.forward_image(image)
        features = output["backbone_fpn"]
        if len(features) != 3:
            raise ValueError("Expected the pinned SAM3 image backbone with three FPN levels")
        return *features, output["vision_pos_enc"][-1]


class Sam3TextEncoderExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.language = model.backbone.language_backbone

    def forward(self, input_ids):
        _, memory = self.language.encoder(input_ids)
        # Upstream attention uses sequence-first features and True for padding.
        return self.language.resizer(memory.transpose(0, 1)), input_ids == 0


class Sam3GroundingDecoderExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, feat0, feat1, feat2, pos2, lang_feat, lang_mask,
                prompt_boxes=None, prompt_labels=None):
        from sam3.model.geometry_encoders import Prompt

        backbone = {
            "backbone_fpn": [feat0, feat1, feat2],
            "vision_pos_enc": [pos2],  # SAM3 grounding uses the last feature level.
            "language_features": lang_feat,
            "language_mask": lang_mask,
        }
        if self.model.num_feature_levels != 1:
            raise ValueError("Expected the pinned SAM3 single-level grounding encoder")
        ids = torch.zeros(1, dtype=torch.long, device=feat0.device)
        find_input = SimpleNamespace(img_ids=ids, text_ids=ids)
        if prompt_boxes is None:
            geometry = self.model._get_dummy_prompt()
        else:
            geometry = Prompt(box_embeddings=prompt_boxes, box_labels=prompt_labels)
        output = self.model.forward_grounding(
            backbone_out=backbone, find_input=find_input, find_target=None, geometric_prompt=geometry
        )
        return tuple(output[name] for name in ("pred_boxes", "pred_logits", "pred_masks", "presence_logit_dec"))


def _verify_onnx_outputs(
    path: Path,
    inputs: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    atol: float = 1e-3,
) -> None:
    """Compare exported ONNX graph outputs numerically against the PyTorch reference tensors."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise SystemExit(
            "--verify requires onnxruntime (not a core dependency); install it into the export "
            "environment or omit --verify."
        ) from exc

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    session = ort.InferenceSession(str(path), providers=[p for p in providers if p in available])
    feed = {name: tensor.detach().cpu().numpy() for name, tensor in zip(input_names, inputs, strict=True)}
    actual = session.run(output_names, feed)
    for name, ref_tensor, got in zip(output_names, expected, actual, strict=True):
        ref = ref_tensor.detach().cpu().numpy()
        if ref.dtype == np.bool_:
            if not np.array_equal(ref, got):
                raise RuntimeError(f"ONNX verification mismatch in {path.name}:{name} (bool outputs differ)")
            continue
        max_diff = float(np.max(np.abs(ref.astype(np.float64) - got.astype(np.float64))))
        if max_diff > atol:
            raise RuntimeError(
                f"ONNX verification mismatch in {path.name}:{name}: max abs diff {max_diff:.6g} > {atol}"
            )
        print(f"[verify] {path.name}:{name} max_abs_diff={max_diff:.3e} <= {atol}")


def export_component(
    wrapper, inputs, path, input_names, output_names, skip_existing=False, verify=False, verify_atol=1e-3
):
    """Export from real upstream output shapes.

    PyTorch 2.10's TorchScript exporter (`dynamo=False`) imports `onnx` (install via
    `uv sync --inexact --extra export`). No separate `onnx.checker` pass runs here; pass
    `verify=True` to compare exported graph outputs numerically against PyTorch via `onnxruntime`.
    """
    wrapper.eval()
    with torch.inference_mode():
        expected = wrapper(*inputs)
        if not (skip_existing and path.is_file() and path.stat().st_size > 0):
            torch.onnx.export(
                wrapper, inputs, str(path), input_names=input_names, output_names=output_names,
                opset_version=DEFAULT_OPSET_VERSION, dynamo=False, do_constant_folding=True,
            )
    if verify:
        _verify_onnx_outputs(path, inputs, expected, input_names, output_names, atol=verify_atol)
    return expected


def _exportable_addmm(activation, linear, value):
    # Upstream fused BF16 addmm has no ONNX symbolic. Use ordinary FP32 ops for export.
    if activation not in (F.relu, nn.ReLU, F.gelu, nn.GELU):
        raise ValueError(f"Unsupported activation: {activation}")
    result = linear(value.to(linear.weight.dtype))
    return F.relu(result) if activation in (F.relu, nn.ReLU) else F.gelu(result)


def _empty_prompt_encoding(
    items: torch.Tensor | None, img_feats: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...], d_model: int
) -> tuple[torch.Tensor, torch.Tensor]:
    is_seq = isinstance(img_feats, (list, tuple))
    ref = img_feats[-1] if is_seq else img_feats
    bs = items.shape[1] if items is not None else (ref.shape[1] if is_seq else ref.shape[0])
    return (
        torch.zeros(0, bs, d_model, device=ref.device, dtype=ref.dtype),
        torch.zeros(bs, 0, device=ref.device, dtype=torch.bool),
    )


def _skip_empty_points(orig):
    """Bypass upstream point encoding when the traced prompt has zero points."""

    @wraps(orig)
    def wrapped(self, points, points_mask, points_labels, img_feats):
        if points is None or points.shape[0] == 0:
            return _empty_prompt_encoding(points, img_feats, self.d_model)
        return orig(self, points, points_mask, points_labels, img_feats)

    return wrapped


def _skip_empty_boxes(orig):
    """Bypass upstream box encoding when the traced prompt has zero boxes."""

    @wraps(orig)
    def wrapped(self, boxes, boxes_mask, boxes_labels, img_feats):
        if boxes is None or boxes.shape[0] == 0:
            return _empty_prompt_encoding(boxes, img_feats, self.d_model)
        return orig(self, boxes, boxes_mask, boxes_labels, img_feats)

    return wrapped


def _skip_empty_concat(orig):
    """Avoid zero-length scatter during TorchScript tracing when either sequence is empty."""

    @wraps(orig)
    def wrapped(seq1, mask1, seq2, mask2, return_index: bool = False):
        if seq1.shape[0] == 0:
            if return_index:
                idx = torch.arange(seq2.shape[0], device=seq2.device)[:, None].expand(-1, seq2.shape[1])
                return seq2, mask2, idx
            return seq2, mask2
        if seq2.shape[0] == 0:
            if return_index:
                idx = torch.zeros(0, seq1.shape[1], device=seq1.device, dtype=torch.long)
                return seq1, mask1, idx
            return seq1, mask1
        return orig(seq1, mask1, seq2, mask2, return_index=return_index)

    return wrapped


def export_sam3_models(
    checkpoint_path: Path,
    output_dir: Path,
    device: str = "cuda",
    skip_existing: bool = False,
    verify: bool = False,
    verify_atol: float = 1e-3,
):
    import sam3
    import sam3.model.geometry_encoders as geo_enc
    import sam3.model.vitdet as vitdet
    import sam3.model_builder as builder

    output_dir.mkdir(parents=True, exist_ok=True)
    orig_encode_points = geo_enc.SequenceGeometryEncoder._encode_points
    orig_encode_boxes = geo_enc.SequenceGeometryEncoder._encode_boxes
    orig_concat = geo_enc.concat_padded_sequences
    # Scope export-only tracing wrappers; do not mutate the caller's SAM3 implementation permanently.
    with (
        patch.object(builder, "_create_vit_backbone", partial(builder._create_vit_backbone, use_rope_real=True)),
        patch.object(vitdet, "addmm_act", _exportable_addmm),
        patch.object(geo_enc.SequenceGeometryEncoder, "_encode_points", _skip_empty_points(orig_encode_points)),
        patch.object(geo_enc.SequenceGeometryEncoder, "_encode_boxes", _skip_empty_boxes(orig_encode_boxes)),
        patch.object(geo_enc, "concat_padded_sequences", _skip_empty_concat(orig_concat)),
    ):
        model = builder.build_sam3_image_model(
            checkpoint_path=str(checkpoint_path), load_from_HF=False, device=device, eval_mode=True
        ).float().eval()
        vision = Sam3VisionEncoderExportWrapper(model).eval()
        text = Sam3TextEncoderExportWrapper(model).eval()
        decoder = Sam3GroundingDecoderExportWrapper(model).eval()
        # The actual forwards supply feature dimensions; no hand-written feature shapes.
        image = torch.rand(1, 3, DEFAULT_SAM3_IMAGE_SIZE, DEFAULT_SAM3_IMAGE_SIZE, device=device) * 2 - 1
        tokens = model.backbone.language_backbone.tokenizer(["metal part"], context_length=DEFAULT_SAM3_CONTEXT_LENGTH).to(device)
        export = partial(export_component, skip_existing=skip_existing, verify=verify, verify_atol=verify_atol)
        features = export(vision, (image,), output_dir / "sam3_vision_encoder.onnx",
                                    ["image"], VISION_NAMES)
        language = export(text, (tokens,), output_dir / "sam3_text_encoder.onnx",
                                    ["input_ids"], TEXT_NAMES)
        inputs = (*features, *language)
        export(decoder, inputs, output_dir / "sam3_mask_decoder.onnx",
                         VISION_NAMES + TEXT_NAMES, PREDICTION_NAMES)
        boxes = torch.tensor([[[0.5, 0.5, 0.3, 0.3]]], device=device)
        labels = torch.ones((1, 1), dtype=torch.long, device=device)
        export(decoder, (*inputs, boxes, labels), output_dir / "sam3_box_decoder.onnx",
                         VISION_NAMES + TEXT_NAMES + ["prompt_boxes", "prompt_labels"], PREDICTION_NAMES)
        # Keep the vocabulary identical to the upstream model used during export.
        vocab = Path(sam3.__file__).parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        shutil.copyfile(vocab, output_dir / vocab.name)


def _default_output_dir() -> Path:
    if preparse_config() or os.environ.get(CONFIG_ENV_VAR) or len(available_profiles()) == 1:
        return settings_from_argv().models_dir
    return models_dir_default()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=_default_output_dir())
    parser.add_argument("--skip-existing", action="store_true", help="Skip re-exporting existing ONNX files")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify each exported ONNX graph numerically against PyTorch using onnxruntime.",
    )
    parser.add_argument(
        "--verify-atol",
        type=float,
        default=1e-3,
        help="Maximum absolute tolerance used with --verify (default: 1e-3).",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        # Upstream SAM3 (96914d2) builds its position-encoding and boxRPB caches with a hardcoded
        # device="cuda" in __init__, so export requires a CUDA device.
        raise SystemExit("Export needs a CUDA device. Select one with CUDA_VISIBLE_DEVICES.")
    export_sam3_models(
        args.checkpoint.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        skip_existing=args.skip_existing,
        verify=args.verify,
        verify_atol=args.verify_atol,
    )


if __name__ == "__main__":
    main()
