# SPDX-License-Identifier: Apache-2.0
"""Replay a WCD publication on fresh VMM allocations, without a model."""

import unittest
from unittest import mock

import msgspec
import torch

from sglang.srt.weight_cache import transport
from sglang.srt.weight_cache.transport import VmmFdTransportBackend
from sglang.srt.weight_cache.vmm_layout import VmmLayout, plan_vmm_pack
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CPU = torch.device("cpu")


def _layout():
    plan = plan_vmm_pack(
        {"a": (torch.ones(256), True), "b": (torch.ones(4), False)},
        device=CPU,
        granularity=4096,
        max_alloc_bytes=1024,
    )
    return VmmLayout(plan.alloc_sizes, plan.entries)


def _reserve(size, *args):
    # Keep a live backing tensor for the lifetime of the reservation.
    reservation = mock.Mock()
    reservation.buffer = torch.empty(size, dtype=torch.uint8)
    reservation.base = reservation.buffer.data_ptr()
    return reservation


def _view(pointer, size, *, device_id):
    storage = torch._C._construct_storage_from_data_pointer(pointer, CPU, size)
    return torch.empty(0, dtype=torch.uint8).set_(storage)


class TestVmmReplay(unittest.TestCase):
    def setUp(self):
        for patch in (
            mock.patch.object(transport, "is_hip", return_value=False),
            mock.patch.object(transport, "tensor_from_pointer", _view),
            mock.patch("torch.cuda.mem_get_info", return_value=(8192, 8192)),
            mock.patch("torch.cuda.empty_cache"),
            mock.patch("torch.cuda.synchronize"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _owner(self):
        backend = VmmFdTransportBackend(
            device=CPU, granularity=4096, max_alloc_bytes=1024
        )
        backend._driver.reserve = mock.Mock(side_effect=_reserve)
        self.addCleanup(backend.close)
        return backend

    def test_round_trip(self):
        weight = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        tensors = {
            "weight": weight,
            "tied": weight,
            "transpose": weight.t(),
            "slice": weight[1:, 2:],
            "bytes": weight.view(torch.uint8),
            "empty": torch.empty(0, 3),
            "scale": torch.ones(3),
            "second_allocation": torch.arange(512, dtype=torch.float32),
        }
        source = self._owner()
        entries = source.prepare_export(
            {name: (tensor, name != "scale") for name, tensor in tensors.items()}
        )
        layout = source.export_layout(entries)
        payload = {k: v.clone() for k, v in source.storage_views(layout).items()}
        source.close()

        # Reordering the entries cannot change which bytes each slot receives.
        wire = msgspec.msgpack.encode(layout)
        replay = msgspec.msgpack.decode(wire, type=VmmLayout)
        replay = VmmLayout(replay.alloc_sizes, dict(reversed(replay.entries.items())))
        self.assertEqual(replay, layout)
        self.assertEqual(
            list(replay.slots().values()), [(0, 0, 96), (0, 512, 12), (1, 0, 2048)]
        )
        self.assertEqual([v.numel() for v in payload.values()], [96, 12, 2048])

        target = self._owner()
        target.allocate_layout(replay)
        self.assertEqual(target.exported_bytes, 8192)
        self.assertEqual(
            target._reservation.map.call_args_list,
            [mock.call(i, 4096, retain_handle=True) for i in (0, 4096)],
        )
        for key, view in target.storage_views(replay).items():
            view.copy_(payload[key])
        restored = {
            name: target.import_tensor(entry) for name, entry in replay.entries.items()
        }
        for name, tensor in tensors.items():
            torch.testing.assert_close(restored[name], tensor, check_stride=True)
        for name in ("tied", "transpose", "slice", "bytes"):
            self.assertIs(
                restored[name].untyped_storage(), restored["weight"].untyped_storage()
            )
        self.assertEqual(target.export_layout(replay.entries), layout)

    def test_reject_invalid_metadata_before_reserving(self):
        backend = self._owner()
        for field, value, reason in (
            ("offset", 4096, "does not fit"),
            ("shape", [300], "needs"),
            ("storage_nbytes", -1, "does not fit"),
        ):
            layout = _layout()
            layout.entries["a"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                backend.allocate_layout(layout)
        layout = _layout()
        layout.entries["b"].update(alloc_index=0, offset=512)
        with self.assertRaisesRegex(ValueError, "overlap"):
            msgspec.msgpack.decode(msgspec.msgpack.encode(layout), type=VmmLayout)
        layout = _layout()
        layout.alloc_sizes[0] = 2048
        with self.assertRaisesRegex(ValueError, "granularity"):
            backend.allocate_layout(layout)
        backend._driver.reserve.assert_not_called()

    def test_refuses_padding_and_stale_views(self):
        backend = self._owner()
        layout = _layout()
        backend.allocate_layout(layout)
        with self.assertRaisesRegex(RuntimeError, "already exported"):
            backend.allocate_layout(layout)
        other = _layout()
        other.entries["a"]["offset"] = 512  # in bounds but not where a was packed
        with self.assertRaisesRegex(ValueError, "mapped slots"):
            backend.storage_views(other)
        backend.close()
        with self.assertRaisesRegex(ValueError, "mapped slots"):
            backend.storage_views(layout)

    def test_empty_publication_and_empty_storage(self):
        for state in ({}, {"empty": (torch.empty(0, 2), False)}):
            source = self._owner()
            layout = source.export_layout(source.prepare_export(state))
            self.assertEqual(source.storage_views(layout), {})
            target = self._owner()
            target.allocate_layout(layout)
            self.assertEqual(target.storage_views(layout), {})
            self.assertEqual(target.num_allocations, len(layout.entries))

    def test_accounts_for_padding_before_reserving(self):
        layout = _layout()
        layout.alloc_sizes[1] = 8192
        backend = self._owner()
        with self.assertRaisesRegex(RuntimeError, "12288 bytes"):
            backend.allocate_layout(layout)
        backend._driver.reserve.assert_not_called()
        # Larger source granularity is fine when the layout fits.
        with mock.patch("torch.cuda.mem_get_info", return_value=(16384, 16384)):
            backend.allocate_layout(layout)
        self.assertEqual(backend.exported_bytes, 12288)

    def test_partial_mapping_rolls_back(self):
        backend = self._owner()
        reservation = _reserve(8192)
        reservation.map.side_effect = [object(), RuntimeError("second map failed")]
        backend._driver.reserve.side_effect = None
        backend._driver.reserve.return_value = reservation
        with self.assertRaisesRegex(RuntimeError, "second map failed"):
            backend.allocate_layout(_layout())
        backend.close()
        reservation.close.assert_called_once()
        self.assertEqual(backend.num_allocations, 0)
        self.assertEqual(backend._handles, [])


if __name__ == "__main__":
    unittest.main()
