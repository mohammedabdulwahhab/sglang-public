# SPDX-License-Identifier: Apache-2.0
"""CPU tests for a two-rank weight archive. Only VMM and the collective are fake."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch
from transformers import PretrainedConfig

from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.weight_cache import archive, ipc_loader
from sglang.srt.weight_cache.archive import StoreExporter, StoreImporter
from sglang.srt.weight_cache.config import build_load_spec
from sglang.srt.weight_cache.coordinator import RankMessage
from sglang.srt.weight_cache.ipc_loader import _IpcSnapshotLoader
from sglang.srt.weight_cache.schema import SnapshotManifest, StorageMeta
from sglang.srt.weight_cache.transport import VmmFdTransportBackend
from sglang.srt.weight_cache.vmm_layout import VmmLayout, plan_vmm_pack
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _spec():
    config = SimpleNamespace(
        hf_config=PretrainedConfig(),
        model_path="tiny",
        revision=None,
        quantization=None,
        dtype=torch.float32,
        is_draft_model=False,
    )
    with (
        get_context().override_server_args(tp_size=2),
        get_parallel().override(
            tp_rank=0,
            pp_rank=0,
            moe_dp_rank=0,
            moe_ep_rank=0,
            moe_dp_group=SimpleNamespace(world_size=1),
        ),
    ):
        return build_load_spec(config, checkpoint_id="tiny", device=torch.device("cpu"))


class TestWeightArchive(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "packed weights"
        self.exporter = StoreExporter(self.path)
        self.spec = _spec()
        # Two IPC names share one stored object. The smaller view is a buffer.
        data = torch.arange(8, dtype=torch.uint8)
        plan = plan_vmm_pack(
            {"w": (data, True), "buf": (data[1::2], False)},
            device=data.device,
            granularity=4096,
            max_alloc_bytes=4096,
        )
        self.layout = VmmLayout(alloc_sizes=plan.alloc_sizes, entries=plan.entries)
        (self.key,) = self.layout.slots()
        self.manifest = SnapshotManifest(
            version="a" * 64,
            spec_digest=self.spec.digest(),
            load_diff=b"ipc-tensors-v1",
            attestation=b"",
            storages={
                "w": StorageMeta(
                    nbytes=8, device="cuda", sharing="shared_ro", device_uuid="old"
                ),
                "buf": StorageMeta(nbytes=4, device="cuda", device_uuid="old"),
            },
            source={
                "transport_backend": "vmm_fd",
                "non_persistent": ["buf"],
                "shuffled": [],
                "small_m_w8a16": {"proj": True},
            },
        )

    def _backend(self, rank):
        backend = Mock(spec=VmmFdTransportBackend)
        backend.name = "vmm_fd"
        backend.exported_bytes = sum(self.layout.alloc_sizes)
        backend.export_layout.return_value = self.layout
        backend.storage_views.return_value = {
            self.key: torch.full((8,), rank, dtype=torch.uint8)
        }
        return backend

    def _stage(self, rank):
        spec = msgspec.structs.replace(self.spec, tp_rank=rank)
        manifest = msgspec.structs.replace(self.manifest, spec_digest=spec.digest())
        return self.exporter.export(
            manifest, self._backend(rank), spec, self.layout.entries
        )

    def _owner(self, sync):
        loader = _IpcSnapshotLoader(owner_backend=self._backend(0), owner_sync=sync)
        loader.spec = self.spec
        loader.publisher.entries = self.layout.entries
        loader._stage(tag=self.spec.digest(), manifest=self.manifest)
        return loader

    def test_round_trip_preserves_ipc_metadata_and_binds_local_gpu(self):
        peer = self._stage(1)

        def gather(message):
            if message.error:
                raise RuntimeError(message.error)
            return [message, RankMessage(agree=message.agree, payload=peer)]

        ref = self._owner(gather).export_weights(self.exporter)
        self.assertEqual(ref, self.path.resolve().as_uri())
        importer = StoreImporter(ref)
        self.assertEqual(importer.tp_size, 2)
        for rank in range(2):
            backend = self._backend(99)
            loader = _IpcSnapshotLoader(owner_backend=backend, tp_rank=rank)
            with (
                patch.object(torch.cuda, "current_device", return_value=rank),
                patch.object(ipc_loader, "current_platform") as platform,
            ):
                platform.get_device_uuid.return_value = f"local-{rank}"
                manifest = loader.import_weights(importer)
            self.assertNotEqual(manifest.version, self.manifest.version)
            self.assertEqual(manifest.version, importer.local_version)
            self.assertEqual(loader.spec.tp_rank, rank)
            self.assertEqual(loader.publisher.entries, self.layout.entries)
            self.assertEqual(manifest.source, self.manifest.source)
            self.assertEqual(manifest.spec_digest, loader.spec.digest())
            for name, meta in self.manifest.storages.items():
                self.assertEqual(
                    manifest.storages[name],
                    msgspec.structs.replace(meta, device_uuid=f"local-{rank}"),
                )
            self.assertEqual(
                backend.storage_views.return_value[self.key].tolist(), [rank] * 8
            )
            self.assertEqual(loader.preloaded_weights_bytes, backend.exported_bytes)
            self.assertTrue(loader.has_shared_weights)
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                loader.import_weights(importer)

    def test_peer_failure_keeps_staged_shard_private(self):
        owner = self._owner(Mock(side_effect=RuntimeError("rank 1: disk full")))
        with self.assertRaisesRegex(RuntimeError, "rank 1: disk full"):
            owner.export_weights(self.exporter)
        self.assertTrue(any((self.path / "shards").iterdir()))
        with self.assertRaises(FileNotFoundError):
            StoreImporter(self.path)
        owner.publisher.backend.close.assert_not_called()

    def test_commit_requires_all_ranks_and_cannot_replace_the_index(self):
        digests = [self._stage(0)]
        with self.assertRaises(ValueError):
            self.exporter.commit(self.spec, digests, self.manifest.version)
        with self.assertRaises(FileNotFoundError):
            StoreImporter(self.path)
        with self.assertRaises(ValueError):
            self.exporter.commit(self.spec, digests * 2, self.manifest.version)
        digests.append(self._stage(1))
        self.exporter.commit(self.spec, digests, self.manifest.version)
        with self.assertRaises(FileExistsError):
            self.exporter.commit(self.spec, digests, self.manifest.version)
        with self.assertRaises(FileExistsError):
            self._stage(0)

    def test_environment_or_metadata_mismatch_precedes_allocation(self):
        digests = [self._stage(rank) for rank in range(2)]
        self.exporter.commit(self.spec, digests, self.manifest.version)
        importer = StoreImporter(self.path)
        target = self._backend(99)
        with (
            patch.object(
                archive, "compute_env_stamp", return_value={"torch_version": "other"}
            ),
            self.assertRaisesRegex(ValueError, "torch_version"),
        ):
            importer.import_into(target, rank=1)
        (self.path / "shards" / digests[1].hex()).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "metadata"):
            importer.import_into(target, rank=1)
        target.allocate_layout.assert_not_called()

    def test_rejects_another_publication_with_the_same_load_spec(self):
        digests = [self._stage(rank) for rank in range(2)]
        self.exporter.commit(self.spec, digests, "b" * 64)
        target = self._backend(99)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            StoreImporter(self.path).import_into(target, rank=0)
        target.allocate_layout.assert_not_called()

    def test_mismatched_named_tensor_fails_before_write(self):
        bad = msgspec.structs.replace(self.manifest, storages={})
        backend = self._backend(0)
        with self.assertRaisesRegex(ValueError, "tensor names"):
            self.exporter.export(bad, backend, self.spec, self.layout.entries)
        backend.storage_views.assert_not_called()

    def test_archive_enforces_the_ipc_wire_format(self):
        bad = msgspec.structs.replace(self.manifest, load_diff=b"unknown")
        with self.assertRaisesRegex(ValueError, "IPC tensor format"):
            self.exporter.export(bad, self._backend(0), self.spec, self.layout.entries)

    def test_export_propagates_failure_and_skips_commit(self):
        def gather(message):
            self.assertIn("disk full", message.error)
            raise RuntimeError(message.error)

        writer = Mock()
        writer.export.side_effect = OSError("disk full")
        with self.assertRaisesRegex(RuntimeError, "disk full"):
            self._owner(gather).export_weights(writer)
        writer.commit.assert_not_called()

    def test_torch_ipc_cannot_export_or_import(self):
        owner = self._owner(Mock())
        owner.publisher.backend.name = "torch_ipc"
        with self.assertRaisesRegex(ValueError, "vmm_fd"):
            owner.export_weights(self.exporter)
        fresh = _IpcSnapshotLoader(owner_backend=owner.publisher.backend)
        with self.assertRaisesRegex(ValueError, "vmm_fd"):
            fresh.import_weights(Mock())
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
