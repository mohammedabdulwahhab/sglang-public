# SPDX-License-Identifier: Apache-2.0
"""Move packed daemon weights between VMM and the snapshot store.

The IPC manifest names tensor views. The store moves the bytes of each
nonempty storage slot once, even when several views share it. Only the
daemon needs to know how those slots fit together in its allocations.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

from .schema import StorageMeta
from .store import StoreTransport
from .transport import VmmFdTransportBackend
from .vmm_layout import VmmLayout


class VmmToStore:
    @staticmethod
    def transfer(
        layout: VmmLayout, *, src: VmmFdTransportBackend, dst: StoreTransport
    ) -> dict[str, Any]:
        """Publish borrowed views, leaving the live daemon's mappings intact."""
        return dst.publish(storages=src.storage_views(layout))


class StoreToVmm:
    @staticmethod
    def transfer(
        layout: VmmLayout,
        *,
        source: dict[str, Any],
        src: StoreTransport,
        dst: VmmFdTransportBackend,
    ) -> None:
        """Restore directly into a new daemon's exportable allocations."""
        slots = {
            key: StorageMeta(nbytes=nbytes, device="cuda")
            for key, (_, _, nbytes) in layout.slots().items()
        }
        with ExitStack() as rollback:

            def allocate():
                dst.allocate_layout(layout)
                rollback.callback(dst.close)
                return dst.storage_views(layout)

            src.fetch_into(source=source, storages_meta=slots, out=allocate)
            rollback.pop_all()
