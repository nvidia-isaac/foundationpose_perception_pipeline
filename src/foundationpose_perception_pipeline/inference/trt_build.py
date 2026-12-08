#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared TensorRT compilation for runtime cache misses and stereo prebuilding.

GPU dependencies are imported only when a build or cache lookup is requested.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
from contextlib import suppress
from pathlib import Path

from foundationpose_perception_pipeline.inference.models import ModelPaths

BYTES_PER_MIB: int = 1 << 20
CHUNK_SIZE_BYTES: int = BYTES_PER_MIB
FINGERPRINT_LENGTH: int = 20
DEFAULT_PRECISION: str = "fp32"
SUPPORTED_PRECISIONS: tuple[str, ...] = ("fp32", "fp16", "bf16")
DEFAULT_DEVICE_ID: int = 0
_ONNX_DATA_LOCATION_EXTERNAL: int = 1
_VC_PLUGIN_NAME: str = "libnvinfer_vc_plugin"

Shape = tuple[int, ...]
Profiles = dict[str, tuple[Shape, Shape, Shape]]


def _environment(device_id: int) -> tuple[str, str]:
    """The TensorRT version and GPU this process would build for."""
    import tensorrt as trt
    from cuda.bindings import runtime as cudart

    status, = cudart.cudaSetDevice(device_id)
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"Cannot select GPU {device_id}: {status}")
    status, properties = cudart.cudaGetDeviceProperties(device_id)
    if status != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"Cannot inspect GPU {device_id}: {status}")
    return str(trt.__version__), bytes(properties.name).split(b"\0", 1)[0].decode()


def _key_spec(
    profiles: Profiles, precision: str, device_id: int, tf32: bool = True, workspace_mb: int | None = None
) -> dict:
    """The cache key: what makes two plans mutually unusable, and is free to compute.

    Deliberately excludes the ONNX digest. Hashing the source to derive a *filename* means
    reading gigabytes before the cache can even be consulted, which for the SAM3 encoders
    dominates startup. Provenance still gets recorded -- see `_sidecar`, which is written at
    build time and checked on reuse -- it just is not on the lookup path.

    `profiles` and `tensorrt` are here because a mismatch in either yields a plan that cannot
    be deserialised or cannot accept the caller's shapes, and both are free to obtain. The
    build options are here so plans built with different settings coexist instead of colliding.
    """
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"Unsupported TensorRT precision: {precision}")
    tensorrt_version, gpu = _environment(device_id)
    return {
        "profiles": profiles, "tensorrt": tensorrt_version, "gpu": gpu,
        "precision": precision, "tf32": tf32, "workspace_mb": workspace_mb,
    }


def _read_varint(stream: io.BufferedReader, limit: int) -> int | None:
    value = 0
    shift = 0
    while stream.tell() < limit:
        raw = stream.read(1)
        if not raw:
            return None
        byte = raw[0]
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value
        shift += 7
        if shift > 63:
            return None
    return None


def _skip_field(stream: io.BufferedReader, wire_type: int, limit: int) -> bool:
    if wire_type == 0:
        return _read_varint(stream, limit) is not None
    if wire_type == 1:
        if stream.tell() + 8 > limit:
            return False
        stream.seek(8, os.SEEK_CUR)
        return True
    if wire_type == 2:
        length = _read_varint(stream, limit)
        if length is None or stream.tell() + length > limit:
            return False
        stream.seek(length, os.SEEK_CUR)
        return True
    if wire_type == 5:
        if stream.tell() + 4 > limit:
            return False
        stream.seek(4, os.SEEK_CUR)
        return True
    return False


def _iter_fields(stream: io.BufferedReader, limit: int):
    while stream.tell() < limit:
        tag = _read_varint(stream, limit)
        if tag is None or tag == 0:
            return
        yield tag >> 3, tag & 0x07


def _read_kv_entry(data: bytes) -> tuple[str, str]:
    buf = io.BufferedReader(io.BytesIO(data))
    key = value = ""
    limit = len(data)
    for field_num, wire_type in _iter_fields(buf, limit):
        if wire_type == 2 and field_num in (1, 2):
            length = _read_varint(buf, limit)
            if length is None or buf.tell() + length > limit:
                break
            text = buf.read(length).decode("utf-8", errors="strict")
            if field_num == 1:
                key = text
            else:
                value = text
        elif not _skip_field(buf, wire_type, limit):
            break
    return key, value


def _scan_tensor_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    data_location = 0
    location: str | None = None
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num == 13 and wire_type == 2:  # TensorProto.external_data
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            key, value = _read_kv_entry(stream.read(length))
            if key == "location" and value:
                location = value
        elif field_num == 14 and wire_type == 0:  # TensorProto.data_location
            val = _read_varint(stream, limit)
            if val is None:
                return
            data_location = val
        elif not _skip_field(stream, wire_type, limit):
            return
    if data_location == _ONNX_DATA_LOCATION_EXTERNAL and location is not None:
        locations.add(location)


def _scan_sparse_tensor_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num in (1, 2) and wire_type == 2:  # SparseTensorProto.{values,indices}
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_tensor_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif not _skip_field(stream, wire_type, limit):
            return


def _scan_attribute_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num in (5, 10) and wire_type == 2:  # AttributeProto.{t,tensors}
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_tensor_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif field_num in (6, 11) and wire_type == 2:  # AttributeProto.{g,graphs}
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_graph_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif not _skip_field(stream, wire_type, limit):
            return


def _scan_node_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num == 5 and wire_type == 2:  # NodeProto.attribute
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_attribute_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif not _skip_field(stream, wire_type, limit):
            return


def _scan_graph_proto(stream: io.BufferedReader, limit: int, locations: set[str]) -> None:
    for field_num, wire_type in _iter_fields(stream, limit):
        if field_num == 1 and wire_type == 2:  # GraphProto.node
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_node_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif field_num == 5 and wire_type == 2:  # GraphProto.initializer
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_tensor_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif field_num == 15 and wire_type == 2:  # GraphProto.sparse_initializer
            length = _read_varint(stream, limit)
            if length is None or stream.tell() + length > limit:
                return
            sub_end = stream.tell() + length
            _scan_sparse_tensor_proto(stream, sub_end, locations)
            stream.seek(sub_end)
        elif not _skip_field(stream, wire_type, limit):
            return


def _external_weight_locations(source: Path) -> list[str]:
    """Read relative external-data paths recorded inside an ONNX ModelProto without loading raw tensors.

    Streams protobuf fields with `seek()` over inline `raw_data`, so multi-gigabyte models inspect in
    milliseconds without requiring the `onnx` package.
    """
    locations: set[str] = set()
    file_size = source.stat().st_size
    try:
        with source.open("rb") as stream:
            for field_num, wire_type in _iter_fields(stream, file_size):
                if field_num == 7 and wire_type == 2:  # ModelProto.graph
                    length = _read_varint(stream, file_size)
                    if length is None or stream.tell() + length > file_size:
                        break
                    sub_end = stream.tell() + length
                    _scan_graph_proto(stream, sub_end, locations)
                    stream.seek(sub_end)
                elif not _skip_field(stream, wire_type, file_size):
                    break
    except (OSError, UnicodeDecodeError):
        return []
    return sorted(locations)


def _source_files(source: Path) -> list[tuple[str, Path]]:
    """Return `(relative_key, resolved_path)` for the ONNX file and every referenced external data file."""
    base = source.parent.resolve()
    files: dict[str, Path] = {source.name: source}
    for loc in _external_weight_locations(source):
        candidate = (base / loc).resolve()
        if not candidate.is_relative_to(base):
            raise ValueError(f"ONNX external weight path {loc!r} escapes {base}")
        rel = candidate.relative_to(base).as_posix()
        files[rel] = candidate
    conventional = source.with_name(source.name + "_data")
    if conventional.is_file():
        files.setdefault(conventional.name, conventional)
    return sorted(files.items())


_FileStatEntry = dict[str, int | str]
_FileIdentity = tuple[tuple[str, int, int, int, int, int], ...]
_READ_ONLY_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


def _snapshot_files(files: list[tuple[str, Path]]) -> tuple[list[_FileStatEntry], _FileIdentity]:
    """Capture `(sidecar_entries, strict_identity)` before or after hashing to detect mid-hash writes."""
    entries: list[_FileStatEntry] = []
    ident: list[tuple[str, int, int, int, int, int]] = []
    for rel, path in files:
        stat = path.stat()
        entries.append({"path": rel, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        ident.append((rel, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return entries, tuple(ident)


def _digest_files_with_legacy(
    files: list[tuple[str, Path]], source: Path | None = None, *, include_legacy: bool = False
) -> tuple[str, str | None]:
    """Compute the canonical digest and (optionally) the pre-`source_files` raw concat digest in one pass."""
    digest = hashlib.sha256()
    if len(files) == 1:
        with files[0][1].open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_SIZE_BYTES), b""):
                digest.update(chunk)
        return digest.hexdigest(), None

    want_legacy = (
        include_legacy
        and source is not None
        and len(files) == 2
        and [rel for rel, _ in files] == [source.name, source.name + "_data"]
    )
    legacy = hashlib.sha256() if want_legacy else None
    digest.update(b"onnx-multi-v1\0")
    for rel, file_path in files:
        header = rel.encode("utf-8")
        digest.update(len(header).to_bytes(4, "big"))
        digest.update(header)
        stat = file_path.stat()
        digest.update(stat.st_size.to_bytes(8, "big"))
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_SIZE_BYTES), b""):
                digest.update(chunk)
                if legacy is not None:
                    legacy.update(chunk)
    return digest.hexdigest(), (legacy.hexdigest() if legacy is not None else None)


def _digest_files(files: list[tuple[str, Path]]) -> str:
    return _digest_files_with_legacy(files)[0]


def _file_digest(path: Path) -> str:
    return _digest_files(_source_files(path))


def _refresh_sidecar_stats(
    sidecar: Path,
    recorded: dict,
    source_name: str,
    entries: list[_FileStatEntry],
    *,
    model_sha256: str | None = None,
) -> None:
    """Persist pre-captured stat metadata atomically after a verified digest match (best-effort)."""
    import tempfile

    source_entry = next((entry for entry in entries if entry["path"] == source_name), None)
    if source_entry is None:
        return
    updated = dict(
        recorded,
        model_sha256=model_sha256 or recorded["model_sha256"],
        model_size=source_entry["size"],
        model_mtime_ns=source_entry["mtime_ns"],
        source_files=entries,
    )
    payload = json.dumps(updated, indent=2)
    temporary: str | None = None
    try:
        with suppress(OSError):
            fd, temporary = tempfile.mkstemp(dir=sidecar.parent, suffix=".plan.json.tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(temporary, sidecar)
            temporary = None
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def _sidecar(source: Path, key: dict, precision: str, tf32: bool, workspace_mb: int | None) -> dict:
    """Everything worth knowing about a built plan, including the source model's provenance.

    Written once per build, where a sha256 is negligible beside compiling an engine. `source_files`
    records `(path, size, mtime_ns)` for the `.onnx` graph and every referenced external weight
    file so a reader can detect re-exports and modified external weights without re-hashing.
    Stats are captured before hashing and confirmed unchanged afterward so a concurrent overwrite
    never pairs new stats with an old digest.
    """
    entries: list[_FileStatEntry] | None = None
    digest = ""
    for _ in range(2):
        files = _source_files(source)
        before_entries, before_ident = _snapshot_files(files)
        digest = _digest_files(files)
        _, after_ident = _snapshot_files(files)
        if before_ident == after_ident:
            entries = before_entries
            break
    source_entry = next((e for e in (entries or ()) if e["path"] == source.name), None)
    payload: dict = dict(
        key,
        model_sha256=digest,
        precision=precision,
        tf32=tf32,
        workspace_mb=workspace_mb,
    )
    if entries is not None and source_entry is not None:
        payload["model_size"] = source_entry["size"]
        payload["model_mtime_ns"] = source_entry["mtime_ns"]
        payload["source_files"] = entries
    return payload


def _recorded_stats_match(source: Path, recorded_files: object) -> bool:
    """Fast-path stat check over every file recorded at build time without re-parsing the ONNX."""
    if not isinstance(recorded_files, list) or not recorded_files:
        return False
    resolved_source = source.resolve()
    base = resolved_source.parent
    saw_source = False
    for entry in recorded_files:
        if not isinstance(entry, dict):
            return False
        rel = entry.get("path")
        if not isinstance(rel, str):
            return False
        candidate = (base / rel).resolve()
        if not candidate.is_relative_to(base):
            return False
        try:
            stat = candidate.stat()
        except OSError:
            return False
        if stat.st_size != entry.get("size") or stat.st_mtime_ns != entry.get("mtime_ns"):
            return False
        if candidate == resolved_source:
            saw_source = True
    if not saw_source:
        return False
    conventional = resolved_source.with_name(resolved_source.name + "_data")
    recorded_names = {entry["path"] for entry in recorded_files}
    return not (conventional.is_file() and conventional.name not in recorded_names)


def _check_reusable(
    destination: Path, source: Path, precision: str, tf32: bool, workspace_mb: int | None
) -> bool:
    """Decide whether the cached plan at `destination` may be served for this request.

    The sidecar is the plan's proof of completion: `build_cached_engine` publishes it only after
    the plan it describes is in place. A generated plan without a readable sidecar is therefore
    an interrupted build (or one copied without its sidecar), not a trustworthy cache hit, and
    returns False so the caller rebuilds it. Hand-supplied plans belong at the named
    `{name}.plan` path or an explicit model path, which never reach this function.

    `precision`, `tf32` and `workspace_mb` are part of the cache key, so a mismatch here means
    the plan or its sidecar was placed by hand under a generated name. Fail rather than serve
    an fp16 plan to a caller that asked for fp32.

    A re-exported ONNX or modified external weight file is caught by comparing `(path, size,
    mtime_ns)` across the graph and all referenced external weights; the digest is only computed
    when those disagree (or when upgrading an older sidecar that lacks `source_files`). A digest
    mismatch logs a warning and returns False so the stale plan is rebuilt automatically.
    """
    import logging

    log = logging.getLogger(__name__)
    sidecar = destination.with_suffix(".plan.json")
    try:
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        recorded = None
    if not isinstance(recorded, dict) or "model_sha256" not in recorded:
        log.warning("%s has no valid sidecar (interrupted build?); rebuilding it", destination.name)
        return False

    for field, wanted in (("precision", precision), ("tf32", tf32), ("workspace_mb", workspace_mb)):
        if field in recorded and recorded[field] != wanted:
            raise RuntimeError(
                f"{destination.name} was built with {field}={recorded[field]!r} but "
                f"{wanted!r} was requested. Delete the plan and rebuild, or pass force=True."
            )

    if not _recorded_stats_match(source, recorded.get("source_files")):
        files = _source_files(source)
        before_entries, before_ident = _snapshot_files(files)
        is_legacy = "source_files" not in recorded
        new_digest, legacy_digest = _digest_files_with_legacy(files, source, include_legacy=is_legacy)
        matched_new = recorded["model_sha256"] == new_digest
        matched_legacy = (
            not matched_new
            and legacy_digest is not None
            and recorded["model_sha256"] == legacy_digest
        )
        if not (matched_new or matched_legacy):
            log.warning(
                "%s is stale (%s or its external weights changed); rebuilding it",
                destination.name,
                source.name,
            )
            return False
        try:
            _, after_ident = _snapshot_files(files)
        except OSError:
            after_ident = None
        if after_ident == before_ident:
            _refresh_sidecar_stats(
                sidecar, recorded, source.name, before_entries, model_sha256=new_digest
            )
            log.debug("%s touched or legacy sidecar verified; refreshed stats for %s", source.name, destination.name)
        else:
            log.debug("%s changed during digest verification; skipping sidecar refresh for %s", source.name, destination.name)
    return True


def _destination(source: Path, key: dict, models_dir: Path | str | None) -> Path:
    fingerprint = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:FINGERPRINT_LENGTH]
    directory = ModelPaths.configured(models_dir).engine_cache
    return directory / f"{source.stem}__{fingerprint}.plan"


def engine_path_for_model(
    onnx_path: Path | str, *, profiles: Profiles | None = None, precision: str = DEFAULT_PRECISION,
    tf32: bool = True, workspace_mb: int | None = None, device_id: int = DEFAULT_DEVICE_ID, models_dir: Path | str | None = None,
) -> Path:
    """Where the plan for this model belongs. Reads nothing; safe before the ONNX exists."""
    source = Path(onnx_path).expanduser().resolve()
    return _destination(source, _key_spec(profiles or {}, precision, device_id, tf32, workspace_mb), models_dir)


def build_cached_engine(
    onnx_path: Path | str, *, input_shapes: dict[str, Shape] | None = None,
    profiles: Profiles | None = None, precision: str = DEFAULT_PRECISION, tf32: bool = True,
    workspace_mb: int | None = None, device_id: int = DEFAULT_DEVICE_ID, models_dir: Path | str | None = None, force: bool = False,
) -> Path:
    """Build a fingerprinted plan, or reuse it. Explicit input_shapes build static profiles."""
    import fcntl
    import logging
    import tempfile

    import tensorrt as trt

    if profiles is not None and input_shapes is not None:
        raise ValueError("Specify profiles or input_shapes, not both")
    profiles = profiles or {name: (shape, shape, shape) for name, shape in (input_shapes or {}).items()}
    source = Path(onnx_path).expanduser().resolve()
    key = _key_spec(profiles, precision, device_id, tf32, workspace_mb)
    destination = _destination(source, key, models_dir)
    def _can_reuse() -> bool:
        return bool(
            not force
            and destination.is_file()
            and destination.stat().st_size
            and _check_reusable(destination, source, precision, tf32, workspace_mb)
        )

    if not destination.parent.is_dir():
        destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_handle = destination.with_suffix(".lock").open("a")
    except OSError as exc:
        if (isinstance(exc, PermissionError) or exc.errno in _READ_ONLY_ERRNOS) and _can_reuse():
            return destination
        raise
    with lock_handle as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _can_reuse():
            return destination
        logging.getLogger(__name__).info("Building TensorRT engine %s from %s", destination, source)
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(source)):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            hint = ""
            if _VC_PLUGIN_NAME in errors:
                hint = (
                    f"\n\nHint: {source.name} uses an op (such as `ai.onnx::RoiAlign` in "
                    "`sam3_box_decoder.onnx`) whose TensorRT parser plugin lives in "
                    f"`libnvinfer_vc_plugin.so.10`, which `tensorrt-cu13-libs` does not bundle. "
                    f"It ships in the declared `tensorrt-lean-cu13-libs=={trt.__version__}` "
                    "dependency; re-run `uv sync --inexact` so the venv matches uv.lock "
                    "(see README.md §2.5)."
                )
            raise RuntimeError(f"Cannot parse {source}:\n{errors}{hint}")
        config = builder.create_builder_config()
        if precision != "fp32":
            config.set_flag(trt.BuilderFlag.FP16 if precision == "fp16" else trt.BuilderFlag.BF16)
        if not tf32:
            config.clear_flag(trt.BuilderFlag.TF32)
        if workspace_mb is not None:
            if workspace_mb <= 0:
                raise ValueError("workspace_mb must be positive")
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * BYTES_PER_MIB)
        profile = builder.create_optimization_profile()
        has_dynamic = False
        for index in range(network.num_inputs):
            tensor = network.get_input(index)
            shapes = profiles.get(tensor.name)
            if any(dim < 0 for dim in tensor.shape):
                if shapes is None:
                    raise ValueError(f"A concrete profile is required for {tensor.name} in {source}")
                profile.set_shape(tensor.name, *shapes)
                has_dynamic = True
            elif shapes is not None and any(tuple(shape) != tuple(tensor.shape) for shape in shapes):
                raise ValueError(f"Profile for {tensor.name} disagrees with fixed ONNX shape {tensor.shape}")
        if has_dynamic:
            config.add_optimization_profile(profile)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT failed to build {source}")
        # Publish as one generation. The sidecar is the plan's proof of completion, so it goes
        # last: drop the old one, swap the plan in atomically, then publish the new sidecar
        # atomically. A crash at any point leaves at worst a plan without a sidecar, which
        # `_check_reusable` rebuilds -- never an old plan paired with new metadata. The plan path
        # itself always holds a complete file, so a concurrent reader never sees it missing.
        sidecar = destination.with_suffix(".plan.json")
        metadata = json.dumps(_sidecar(source, key, precision, tf32, workspace_mb), indent=2)
        temporaries: list[str] = []
        try:
            fd, temporary = tempfile.mkstemp(dir=destination.parent, suffix=".plan.tmp")
            temporaries.append(temporary)
            with os.fdopen(fd, "wb") as handle:
                handle.write(serialized)
            fd, temporary_sidecar = tempfile.mkstemp(dir=destination.parent, suffix=".plan.json.tmp")
            temporaries.append(temporary_sidecar)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(metadata)
            sidecar.unlink(missing_ok=True)
            os.replace(temporary, destination)
            os.replace(temporary_sidecar, sidecar)
        finally:
            for path in temporaries:
                Path(path).unlink(missing_ok=True)
        return destination
