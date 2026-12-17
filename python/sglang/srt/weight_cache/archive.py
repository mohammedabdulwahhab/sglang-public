# SPDX-License-Identifier: Apache-2.0
"""A portable, immutable WCD publication in a directory.

The root index is the commit point. It names one metadata blob per TP rank,
each of which links the named IPC tensors to a packed VMM layout and the
store's objects. Only digests cross the rank collective. The archive owns
its object directory, separate from the snapshot loader's GC policies.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import secrets
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

import msgspec
import torch

from .protocol import IPC_TENSORS_FORMAT, compute_env_stamp
from .schema import SNAPSHOT_REVISION, LoadSpec, SnapshotManifest
from .store import MAX_MANIFEST_BYTES, FsStore, StoreTransport
from .store_transfer import StoreToVmm, VmmToStore
from .transport import VMM_FD_BACKEND, VmmFdTransportBackend
from .vmm_layout import VmmLayout, parse_dtype

_INDEX = "index.json"


class _Index(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    format: Literal["sglang-wcd-vmm-v1"]
    publication: str
    group_digest: str
    shards: list[str]  # SHA-256 of each rank's metadata, in TP rank order


class _Shard(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    spec: LoadSpec
    manifest: SnapshotManifest
    layout: VmmLayout
    # Keep the store's slot references separate. The IPC source carries
    # serving metadata (e.g. non-persistent buffers) needed after import.
    source: dict[str, Any]


def _directory(location: str | os.PathLike) -> FsStore:
    path = os.fspath(location)
    if not path:
        raise ValueError("A weight archive needs a directory")
    if "://" in path:
        uri = urlsplit(path)
        if (
            uri.scheme != "file"
            or uri.netloc
            or uri.query
            or uri.fragment
            or not uri.path.startswith("/")
        ):
            raise ValueError(
                "Expected a local directory or file:///path for the weight archive"
            )
        path = unquote(uri.path)
    return FsStore(path)


def _check_publication(spec: LoadSpec, manifest: SnapshotManifest, layout: VmmLayout):
    if spec.pp_size != 1 or not 0 <= spec.tp_rank < spec.tp_size or spec.pp_rank != 0:
        raise ValueError("Weight archives require TP ranks with PP size 1")
    if spec.digest() != manifest.spec_digest:
        raise ValueError("Archived manifest does not match its load spec")
    if manifest.load_diff != IPC_TENSORS_FORMAT:
        raise ValueError("Unsupported IPC tensor format in weight archive")
    if spec.platform == "cuda" and torch.cuda.is_available():
        # The default environment stamp can refer to GPU 0. Also check the
        # device selected by this worker before exposing or allocating memory.
        major, minor = torch.cuda.get_device_capability()
        if spec.device_capability != f"{major}.{minor}":
            raise ValueError("Weight archive incompatible with the selected GPU")
    if manifest.source.get("transport_backend") != VMM_FD_BACKEND:
        raise ValueError("Weight archives require vmm_fd")
    if manifest.storages.keys() != layout.entries.keys():
        raise ValueError("Archived tensor names do not match the VMM layout")
    for name, entry in layout.entries.items():
        meta = manifest.storages[name]
        size = math.prod(entry["shape"]) * parse_dtype(entry["dtype"]).itemsize
        if (
            meta.device != "cuda"
            or meta.nbytes != size
            or (meta.sharing == "shared_ro") != entry["is_param"]
        ):
            raise ValueError(f"Archived tensor {name!r} does not match the VMM layout")


class StoreExporter:
    """Stage each rank independently. Only the leader can commit the index."""

    def __init__(self, path: str | os.PathLike):
        self.store = _directory(path)
        self.ref = Path(self.store.root).as_uri()

    def export(
        self,
        manifest: SnapshotManifest,
        vmm: VmmFdTransportBackend,
        spec: LoadSpec,
        entries: dict,
    ) -> bytes:
        if self.store.size(_INDEX) is not None:
            raise FileExistsError(f"Weight archive already exists at {self.ref}")
        layout = vmm.export_layout(entries)
        _check_publication(spec, manifest, layout)
        source = VmmToStore.transfer(layout, src=vmm, dst=StoreTransport(self.store))
        data = msgspec.msgpack.encode(_Shard(spec, manifest, layout, source))
        if len(data) > MAX_MANIFEST_BYTES:
            raise ValueError("Weight archive shard metadata exceeds the size limit")
        digest = hashlib.sha256(data)
        self.store.write(f"shards/{digest.hexdigest()}", data)
        return digest.digest()

    def commit(self, spec: LoadSpec, digests: list[bytes], publication: str) -> None:
        if (
            len(digests) != spec.tp_size
            or len(set(digests)) != spec.tp_size
            or any(len(d) != 32 for d in digests)
        ):
            raise ValueError("Incomplete weight archive")
        index = _Index(
            "sglang-wcd-vmm-v1",
            publication,
            spec.digest(include_rank=False),
            [d.hex() for d in digests],
        )
        if not self.store.write(_INDEX, msgspec.json.encode(index), exclusive=True):
            raise FileExistsError(f"Weight archive already exists at {self.ref}")


class StoreImporter:
    """Read one committed index in the launcher, then only local data per rank."""

    def __init__(self, path: str | os.PathLike):
        self.store = _directory(path)
        data = self.store.read(_INDEX, limit=1 << 20)
        if data is None:
            raise FileNotFoundError(f"No committed weight archive at {self.store.root}")
        self.index = msgspec.json.decode(data, type=_Index)
        shards = self.index.shards
        if (
            not shards
            or len(set(shards)) != len(shards)
            or not all(re.fullmatch("[0-9a-f]{64}", d) for d in shards)
        ):
            raise ValueError("Invalid weight archive rank index")
        # The launcher passes one importer to all ranks. This new publication
        # gets its own identity even if two WCDs use the same archive.
        self.local_version = secrets.token_hex(32)

    @property
    def tp_size(self) -> int:
        return len(self.index.shards)

    def _read_shard(self, rank: int) -> _Shard:
        if not 0 <= rank < self.tp_size:
            raise ValueError(f"Missing TP rank {rank} in weight archive")
        digest = self.index.shards[rank]
        data = self.store.read(f"shards/{digest}", limit=MAX_MANIFEST_BYTES)
        if data is None or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Missing or damaged archive metadata for rank {rank}")
        shard = msgspec.msgpack.decode(data, type=_Shard)
        spec = shard.spec
        if (
            shard.manifest.version != self.index.publication
            or spec.tp_size != self.tp_size
            or spec.tp_rank != rank
            or spec.digest(include_rank=False) != self.index.group_digest
        ):
            raise ValueError(f"Incompatible weight archive shard for TP rank {rank}")
        _check_publication(spec, shard.manifest, shard.layout)
        for field, expected in dict(
            compute_env_stamp(), snapshot_revision=SNAPSHOT_REVISION
        ).items():
            if getattr(spec, field) != expected:
                raise ValueError(f"Weight archive incompatible with local {field}")
        return shard

    def import_into(self, vmm: VmmFdTransportBackend, *, rank: int) -> _Shard:
        shard = self._read_shard(rank)
        StoreToVmm.transfer(
            shard.layout, source=shard.source, src=StoreTransport(self.store), dst=vmm
        )
        return shard
