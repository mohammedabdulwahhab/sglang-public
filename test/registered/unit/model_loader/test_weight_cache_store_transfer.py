# SPDX-License-Identifier: Apache-2.0
"""Exercise the filesystem transport with CPU buffers standing in for VMM."""

import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.weight_cache.schema import StorageMeta
from sglang.srt.weight_cache.store import FsStore, StoreTransport, object_key
from sglang.srt.weight_cache.store_transfer import StoreToVmm, VmmToStore
from sglang.srt.weight_cache.transport import VmmFdTransportBackend
from sglang.srt.weight_cache.vmm_layout import VmmLayout, plan_vmm_pack
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestStoreTransfer(CustomTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = FsStore(directory.name)
        self.transport = StoreTransport(self.store)

    def test_read_into_views_preserves_padding_and_destination_identity(self):
        values = {"a": torch.arange(4, dtype=torch.uint8)}
        source = self.transport.publish(storages=values)
        # Inference mode is thread local. A worker filling a daemon buffer
        # must also be able to write a tensor created in the caller's mode.
        with torch.inference_mode():
            allocation = torch.full((6,), 99, dtype=torch.uint8)
            views = {"a": allocation[1:5]}
        with patch.object(torch, "empty", side_effect=AssertionError):
            result = self.transport.fetch_into(
                source=source,
                storages_meta={"a": StorageMeta(nbytes=4, device="cpu")},
                out=views,
            )
        self.assertIs(result, views)
        self.assertEqual(allocation.tolist(), [99, 0, 1, 2, 3, 99])

    def test_bad_destinations_fail_before_any_read(self):
        values = {
            "a": torch.arange(4, dtype=torch.uint8),
            "b": torch.zeros(4, dtype=torch.uint8),
        }
        source = self.transport.publish(storages=values)
        meta = {name: StorageMeta(nbytes=4, device="cpu") for name in values}
        allocation = torch.empty(8, dtype=torch.uint8)
        good = {"a": allocation[:4]}
        invalid = [
            good,
            dict(good, b=allocation[4:], c=allocation),
            dict(good, b=allocation[3:7]),
            dict(good, b=allocation[4:7]),
            dict(good, b=allocation[4:].view(2, 2)),
            dict(good, b=allocation[::2]),
            dict(good, b=torch.empty(4, dtype=torch.int8)),
            dict(good, b=torch.empty(4, dtype=torch.uint8, device="meta")),
        ]
        with patch.object(self.store, "read_into") as read:
            for i, out in enumerate(invalid):
                with (
                    self.subTest(i=i),
                    self.assertRaisesRegex(ValueError, "destination"),
                ):
                    self.transport.fetch_into(
                        source=source, storages_meta=meta, out=out
                    )
            read.assert_not_called()

    def _publish(self):
        weight = torch.arange(16, dtype=torch.uint8)
        plan = plan_vmm_pack(
            {
                "weight": (weight.view(4, 4), True),
                "tied": (weight[2::3], True),
                "empty": (torch.empty(0), False),
            },
            device=torch.device("cpu"),
            granularity=4096,
            max_alloc_bytes=4096,
        )
        layout = VmmLayout(alloc_sizes=plan.alloc_sizes, entries=plan.entries)
        (key,) = layout.slots()
        backend = Mock(spec=VmmFdTransportBackend)
        backend.storage_views.return_value = {key: weight}
        source = VmmToStore.transfer(layout, src=backend, dst=self.transport)
        backend.close.assert_not_called()
        self.assertEqual(list(source["objects"]), [key])
        return layout, key, source

    def test_tied_views_share_one_object_and_one_write(self):
        layout, key, source = self._publish()
        target = Mock(spec=VmmFdTransportBackend)
        data = torch.empty(16, dtype=torch.uint8)
        target.storage_views.return_value = {key: data}
        StoreToVmm.transfer(layout, source=source, src=self.transport, dst=target)
        self.assertEqual(data.tolist(), list(range(16)))
        target.allocate_layout.assert_called_once_with(layout)
        target.close.assert_not_called()

    def test_missing_object_fails_before_allocation(self):
        layout, key, source = self._publish()
        self.store.delete(object_key(source["objects"][key]))
        target = Mock(spec=VmmFdTransportBackend)
        with self.assertRaisesRegex(RuntimeError, "None bytes"):
            StoreToVmm.transfer(layout, source=source, src=self.transport, dst=target)
        target.allocate_layout.assert_not_called()

    def test_digest_failure_closes_new_mappings(self):
        layout, key, source = self._publish()
        self.store.write(object_key(source["objects"][key]), bytes(16))
        target = Mock(spec=VmmFdTransportBackend)
        target.storage_views.return_value = {key: torch.empty(16, dtype=torch.uint8)}
        with self.assertRaisesRegex(RuntimeError, "not what their names say"):
            StoreToVmm.transfer(layout, source=source, src=self.transport, dst=target)
        target.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
