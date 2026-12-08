#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for `trt_build` caching, external weights, locks, and `ModelPaths`.

Runs without a GPU via ``PYTHONPATH=src python -m unittest discover -s test``.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat as stat_mod
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from foundationpose_perception_pipeline.config import MODELS_DIR_ENV_VAR, models_dir_default
from foundationpose_perception_pipeline.inference import trt_build
from foundationpose_perception_pipeline.inference.models import ModelPaths


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field_varint(field_num: int, value: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(value)


def _field_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _make_external_onnx(locations: list[str], *, inline_payload: bytes = b"") -> bytes:
    """Construct a minimal valid ONNX ModelProto with external-data initializers."""
    initializers = []
    for loc in locations:
        kv = _field_bytes(1, b"location") + _field_bytes(2, loc.encode("utf-8"))
        tensor = _field_bytes(13, kv) + _field_varint(14, 1)  # EXTERNAL = 1
        initializers.append(_field_bytes(5, tensor))
    if inline_payload:
        inline_tensor = _field_bytes(9, inline_payload)
        initializers.append(_field_bytes(5, inline_tensor))
    graph = b"".join(initializers)
    return _field_varint(1, 9) + _field_bytes(7, graph)


def _make_fake_trt(parse_ok: bool = True, parse_error: str = "", serialized: bytes = b"PLAN") -> tuple[types.ModuleType, dict[str, int]]:
    calls = {"builds": 0}

    class _FakeLogger:
        WARNING = 1

        def __init__(self, level: int) -> None:
            self.level = level

    class _FakeFlag:
        EXPLICIT_BATCH = 0

    class _FakeBuilderFlag:
        FP16 = 1
        BF16 = 2
        TF32 = 3

    class _FakePool:
        WORKSPACE = 1

    class _FakeNetwork:
        num_inputs = 0

    class _FakeConfig:
        def set_flag(self, _flag: int) -> None:
            pass

        def clear_flag(self, _flag: int) -> None:
            pass

        def set_memory_pool_limit(self, _pool: int, _limit: int) -> None:
            pass

        def add_optimization_profile(self, _prof: object) -> None:
            pass

    class _FakeParser:
        def __init__(self, _net: object, _log: object) -> None:
            self.num_errors = 0 if parse_ok else 1

        def parse_from_file(self, _path: str) -> bool:
            return parse_ok

        def get_error(self, _idx: int) -> str:
            return parse_error

    class _FakeBuilder:
        def __init__(self, _log: object) -> None:
            pass

        def create_network(self, _flags: int) -> _FakeNetwork:
            return _FakeNetwork()

        def create_builder_config(self) -> _FakeConfig:
            return _FakeConfig()

        def create_optimization_profile(self) -> object:
            return object()

        def build_serialized_network(self, _net: object, _cfg: object) -> bytes:
            calls["builds"] += 1
            return serialized

    mod = types.ModuleType("tensorrt")
    mod.__version__ = "10.16.1.11"
    mod.Logger = _FakeLogger
    mod.NetworkDefinitionCreationFlag = _FakeFlag
    mod.BuilderFlag = _FakeBuilderFlag
    mod.MemoryPoolType = _FakePool
    mod.OnnxParser = _FakeParser
    mod.Builder = _FakeBuilder
    mod.init_libnvinfer_plugins = lambda _log, _ns: True
    return mod, calls


class TrtBuildCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_fingerprint_separates_build_options(self) -> None:
        onnx = self.root / "model.onnx"
        onnx.write_bytes(b"dummy")
        with patch.object(trt_build, "_environment", return_value=("10.16.1.11", "TestGPU")):
            p_fp32 = trt_build.engine_path_for_model(onnx, precision="fp32", models_dir=self.root)
            p_fp16 = trt_build.engine_path_for_model(onnx, precision="fp16", models_dir=self.root)
            p_no_tf32 = trt_build.engine_path_for_model(onnx, precision="fp32", tf32=False, models_dir=self.root)
            p_ws = trt_build.engine_path_for_model(onnx, precision="fp32", workspace_mb=2048, models_dir=self.root)
            p_same = trt_build.engine_path_for_model(onnx, precision="fp32", models_dir=self.root)
        self.assertEqual(p_fp32, p_same)
        self.assertEqual(len({p_fp32, p_fp16, p_no_tf32, p_ws}), 4)

    def test_external_weight_locations_and_staleness(self) -> None:
        weights_dir = self.root / "weights"
        weights_dir.mkdir()
        ext = weights_dir / "custom_shard.bin"
        ext.write_bytes(b"weights-v1")
        onnx = self.root / "net.onnx"
        onnx.write_bytes(_make_external_onnx(["weights/custom_shard.bin"], inline_payload=b"x" * 1024))

        self.assertEqual(trt_build._external_weight_locations(onnx), ["weights/custom_shard.bin"])
        key = {"profiles": {}, "tensorrt": "10.16.1.11", "gpu": "TestGPU", "precision": "fp32", "tf32": True, "workspace_mb": None}
        plan = self.root / "engine_cache" / "net__abc.plan"
        plan.parent.mkdir(parents=True)
        plan.write_bytes(b"plan-v1")
        sidecar = plan.with_suffix(".plan.json")
        sidecar.write_text(json.dumps(trt_build._sidecar(onnx, key, "fp32", True, None)), encoding="utf-8")

        # Fast-path hit without recomputing sha256.
        with patch.object(trt_build, "_digest_files_with_legacy", side_effect=AssertionError("should not hash on hit")):
            self.assertTrue(trt_build._check_reusable(plan, onnx, "fp32", True, None))

        # Touching mtime without changing content reuses and refreshes sidecar stats.
        st = ext.stat()
        os.utime(ext, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        self.assertTrue(trt_build._check_reusable(plan, onnx, "fp32", True, None))
        with patch.object(
            trt_build, "_digest_files_with_legacy", side_effect=AssertionError("should not re-hash after refresh")
        ):
            self.assertTrue(trt_build._check_reusable(plan, onnx, "fp32", True, None))

        # Legacy sidecar for a custom (non-.onnx_data) external weight file only hashed the .onnx
        # prior to 445d06d, so it must trigger a one-time rebuild rather than trust unhashed weights.
        legacy_custom = json.loads(sidecar.read_text(encoding="utf-8"))
        legacy_custom.pop("source_files", None)
        legacy_custom["model_sha256"] = hashlib.sha256(onnx.read_bytes()).hexdigest()
        sidecar.write_text(json.dumps(legacy_custom), encoding="utf-8")
        with self.assertLogs(trt_build.__name__, level="WARNING") as logs:
            self.assertFalse(trt_build._check_reusable(plan, onnx, "fp32", True, None))
        self.assertTrue(any("stale" in msg for msg in logs.output))

        # Restore current sidecar, then verify mutating the external weight file triggers rebuild.
        sidecar.write_text(json.dumps(trt_build._sidecar(onnx, key, "fp32", True, None)), encoding="utf-8")
        ext.write_bytes(b"weights-v2")
        with self.assertLogs(trt_build.__name__, level="WARNING") as logs:
            self.assertFalse(trt_build._check_reusable(plan, onnx, "fp32", True, None))
        self.assertTrue(any("stale" in msg for msg in logs.output))

    def test_legacy_onnx_data_sidecar_migration(self) -> None:
        onnx = self.root / "net.onnx"
        ext = self.root / "net.onnx_data"
        onnx_bytes = _make_external_onnx(["net.onnx_data"])
        ext_bytes = b"legacy-weights-v1"
        onnx.write_bytes(onnx_bytes)
        ext.write_bytes(ext_bytes)

        plan = self.root / "engine_cache" / "net__legacy.plan"
        plan.parent.mkdir(parents=True)
        plan.write_bytes(b"plan-v1")
        sidecar = plan.with_suffix(".plan.json")
        legacy_digest = hashlib.sha256(onnx_bytes + ext_bytes).hexdigest()
        st = onnx.stat()
        legacy_meta = {
            "profiles": {},
            "tensorrt": "10.16.1.11",
            "gpu": "TestGPU",
            "precision": "fp32",
            "tf32": True,
            "workspace_mb": None,
            "model_sha256": legacy_digest,
            "model_size": st.st_size,
            "model_mtime_ns": st.st_mtime_ns,
        }
        sidecar.write_text(json.dumps(legacy_meta), encoding="utf-8")

        # Genuine pre-445d06d sidecar matches in one pass and upgrades to onnx-multi-v1 + source_files.
        self.assertTrue(trt_build._check_reusable(plan, onnx, "fp32", True, None))
        upgraded = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(upgraded["model_sha256"], trt_build._file_digest(onnx))
        self.assertNotEqual(upgraded["model_sha256"], legacy_digest)
        self.assertEqual([e["path"] for e in upgraded["source_files"]], ["net.onnx", "net.onnx_data"])
        with patch.object(
            trt_build, "_digest_files_with_legacy", side_effect=AssertionError("should hit fast path after upgrade")
        ):
            self.assertTrue(trt_build._check_reusable(plan, onnx, "fp32", True, None))

        # Mutated external weights against a legacy sidecar trigger a rebuild.
        sidecar.write_text(json.dumps(legacy_meta), encoding="utf-8")
        ext.write_bytes(b"legacy-weights-v2")
        with self.assertLogs(trt_build.__name__, level="WARNING") as logs:
            self.assertFalse(trt_build._check_reusable(plan, onnx, "fp32", True, None))
        self.assertTrue(any("stale" in msg for msg in logs.output))

    def test_concurrent_reexport_during_refresh_does_not_poison_sidecar(self) -> None:
        onnx = self.root / "net.onnx"
        ext = self.root / "net.onnx_data"
        onnx.write_bytes(_make_external_onnx(["net.onnx_data"]))
        ext.write_bytes(b"weights-v1")

        key = {"profiles": {}, "tensorrt": "10.16.1.11", "gpu": "TestGPU", "precision": "fp32", "tf32": True, "workspace_mb": None}
        plan = self.root / "engine_cache" / "net__race.plan"
        plan.parent.mkdir(parents=True)
        plan.write_bytes(b"plan-v1")
        sidecar = plan.with_suffix(".plan.json")
        initial = trt_build._sidecar(onnx, key, "fp32", True, None)
        sidecar.write_text(json.dumps(initial), encoding="utf-8")

        # Touch mtime to force digest check, then overwrite weights right after hashing completes.
        st = ext.stat()
        os.utime(ext, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        real_digest = trt_build._digest_files_with_legacy

        def _racy_digest(*args, **kwargs):
            result = real_digest(*args, **kwargs)
            ext.write_bytes(b"weights-v2-longer")
            return result

        with patch.object(trt_build, "_digest_files_with_legacy", side_effect=_racy_digest):
            self.assertTrue(trt_build._check_reusable(plan, onnx, "fp32", True, None))

        # Sidecar must NOT record v2's stats with v1's digest; next lookup must reject stale plan.
        self.assertEqual(json.loads(sidecar.read_text(encoding="utf-8")), initial)
        with self.assertLogs(trt_build.__name__, level="WARNING") as logs:
            self.assertFalse(trt_build._check_reusable(plan, onnx, "fp32", True, None))
        self.assertTrue(any("stale" in msg for msg in logs.output))

        # Same guard in _sidecar(): if weights keep changing during hashing, omit source_files.
        counter = {"n": 0}
        real_single_digest = trt_build._digest_files

        def _racy_build_digest(files):
            counter["n"] += 1
            res = real_single_digest(files)
            ext.write_bytes(f"weights-moving-{counter['n']}".encode())
            return res

        with patch.object(trt_build, "_digest_files", side_effect=_racy_build_digest):
            meta = trt_build._sidecar(onnx, key, "fp32", True, None)
        self.assertNotIn("source_files", meta)
        self.assertIn("model_sha256", meta)

    def test_read_only_engine_cache_reuses_valid_plan_via_build_cached_engine(self) -> None:
        onnx = self.root / "m.onnx"
        onnx.write_bytes(b"single-file-v1")
        fake_trt, calls = _make_fake_trt(serialized=b"PLAN-DATA")
        with (
            patch.dict(sys.modules, {"tensorrt": fake_trt}),
            patch.object(trt_build, "_environment", return_value=("10.16.1.11", "TestGPU")),
        ):
            plan = trt_build.build_cached_engine(onnx, models_dir=self.root)
            self.assertEqual(calls["builds"], 1)
            cache_dir = plan.parent
            sidecar = plan.with_suffix(".plan.json")

            # Remove the .lock file and make the cache directory read-only when non-root.
            plan.with_suffix(".lock").unlink(missing_ok=True)
            if os.geteuid() != 0:
                try:
                    cache_dir.chmod(stat_mod.S_IRUSR | stat_mod.S_IXUSR)
                    reused = trt_build.build_cached_engine(onnx, models_dir=self.root)
                    self.assertEqual(reused, plan)
                    self.assertEqual(calls["builds"], 1)

                    # Legacy single-file sidecar (no source_files) also succeeds without failing refresh.
                    cache_dir.chmod(stat_mod.S_IRWXU)
                    legacy = json.loads(sidecar.read_text(encoding="utf-8"))
                    legacy.pop("source_files", None)
                    sidecar.write_text(json.dumps(legacy), encoding="utf-8")
                    cache_dir.chmod(stat_mod.S_IRUSR | stat_mod.S_IXUSR)
                    reused = trt_build.build_cached_engine(onnx, models_dir=self.root)
                    self.assertEqual(reused, plan)
                    self.assertEqual(calls["builds"], 1)

                    # Stale plan on a read-only cache fails with PermissionError instead of silently reusing.
                    onnx.write_bytes(b"single-file-v2")
                    with (
                        self.assertLogs(trt_build.__name__, level="WARNING"),
                        self.assertRaises(PermissionError),
                    ):
                        trt_build.build_cached_engine(onnx, models_dir=self.root)
                finally:
                    cache_dir.chmod(stat_mod.S_IRWXU)
                onnx.write_bytes(b"single-file-v1")

            # Exercise EROFS branch regardless of uid.
            real_open = Path.open

            def _erofs_lock(self_path: Path, *args, **kwargs):
                if self_path.suffix == ".lock":
                    raise OSError(errno.EROFS, "Read-only file system")
                return real_open(self_path, *args, **kwargs)

            with patch.object(Path, "open", _erofs_lock):
                self.assertEqual(trt_build.build_cached_engine(onnx, models_dir=self.root), plan)
                self.assertEqual(calls["builds"], 1)

    def test_external_weight_path_traversal_rejected(self) -> None:
        onnx = self.root / "evil.onnx"
        onnx.write_bytes(_make_external_onnx(["../outside.bin"]))
        with self.assertRaises(ValueError):
            trt_build._source_files(onnx)

    def test_interrupted_build_missing_or_corrupt_sidecar_rebuilds(self) -> None:
        onnx = self.root / "m.onnx"
        onnx.write_bytes(b"v1")
        fake_trt, calls = _make_fake_trt(serialized=b"PLAN-DATA")
        with (
            patch.dict(sys.modules, {"tensorrt": fake_trt}),
            patch.object(trt_build, "_environment", return_value=("10.16.1.11", "TestGPU")),
        ):
            plan = trt_build.build_cached_engine(onnx, models_dir=self.root)
            self.assertEqual(calls["builds"], 1)
            self.assertTrue(plan.with_suffix(".plan.json").is_file())

            # Second call is a cache hit.
            trt_build.build_cached_engine(onnx, models_dir=self.root)
            self.assertEqual(calls["builds"], 1)

            # Drop sidecar (simulates crash before final rename) -> rebuilds cleanly.
            plan.with_suffix(".plan.json").unlink()
            with self.assertLogs(trt_build.__name__, level="WARNING"):
                trt_build.build_cached_engine(onnx, models_dir=self.root)
            self.assertEqual(calls["builds"], 2)

            # Corrupt sidecar -> rebuilds cleanly.
            plan.with_suffix(".plan.json").write_text("{not-json", encoding="utf-8")
            with self.assertLogs(trt_build.__name__, level="WARNING"):
                trt_build.build_cached_engine(onnx, models_dir=self.root)
            self.assertEqual(calls["builds"], 3)

            # Re-exported ONNX at same path -> warns and rebuilds instead of crashing.
            onnx.write_bytes(b"v2-reexported")
            with self.assertLogs(trt_build.__name__, level="WARNING"):
                trt_build.build_cached_engine(onnx, models_dir=self.root)
            self.assertEqual(calls["builds"], 4)

    def test_sidecar_option_mismatch_raises(self) -> None:
        onnx = self.root / "m.onnx"
        onnx.write_bytes(b"v1")
        plan = self.root / "m__deadbeef.plan"
        plan.write_bytes(b"plan")
        plan.with_suffix(".plan.json").write_text(
            json.dumps({"model_sha256": "abc", "precision": "fp16", "tf32": True, "workspace_mb": None}),
            encoding="utf-8",
        )
        with self.assertRaises(RuntimeError):
            trt_build._check_reusable(plan, onnx, "fp32", True, None)

    def test_vc_plugin_parse_error_includes_actionable_hint(self) -> None:
        onnx = self.root / "sam3_box_decoder.onnx"
        onnx.write_bytes(b"dummy")
        fake_trt, _ = _make_fake_trt(
            parse_ok=False,
            parse_error="INTERNAL_ERROR: Unable to open library: libnvinfer_vc_plugin.so.10",
        )
        with (
            patch.dict(sys.modules, {"tensorrt": fake_trt}),
            patch.object(trt_build, "_environment", return_value=("10.16.1.11", "TestGPU")),
            self.assertRaises(RuntimeError) as ctx,
        ):
            trt_build.build_cached_engine(onnx, models_dir=self.root)
        self.assertIn("RoiAlign", str(ctx.exception))
        self.assertIn("tensorrt-lean-cu13-libs==10.16.1.11", str(ctx.exception))

    def test_models_dir_default_ignores_sys_argv_and_uses_prefixed_env(self) -> None:
        custom = self.root / "custom_models"
        with (
            patch.object(sys, "argv", ["prog", "--config", "does_not_exist.yaml", "--dataset", "nope"]),
            patch.dict(os.environ, {MODELS_DIR_ENV_VAR: str(custom)}, clear=False),
        ):
            self.assertEqual(models_dir_default(), custom.resolve())
            self.assertEqual(ModelPaths.configured().root, custom.resolve())


if __name__ == "__main__":
    unittest.main()
