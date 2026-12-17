# SPDX-License-Identifier: Apache-2.0
"""GPU round trip through two independent weight cache daemons.

    python test/manual/test_weight_cache_archive_e2e.py --tp-size 1
    python test/manual/test_weight_cache_archive_e2e.py --tp-size 2 --model-path /path/to/Qwen3-0.6B

Requires one CUDA GPU per rank and enough temporary disk space for the archive.
"""

import argparse
import hashlib
import json
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import requests
import torch
from huggingface_hub import snapshot_download

from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
from sglang.srt.utils import kill_process_tree
from sglang.srt.weight_cache.protocol import (
    PROTOCOL_VERSION,
    get_ready_path,
    get_socket_path,
    recv_msg,
    send_msg,
)
from sglang.srt.weight_cache.transport import VmmFdTransportBackend
from sglang.srt.weight_cache.vmm_layout import VmmLayout
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    find_available_port,
    popen_launch_server,
    terminate_and_kill_process_tree,
)


@contextmanager
def _daemon(tp_size, *args):
    # Every launch gets private endpoints. A stale ready file or another
    # daemon serving the same model must never satisfy this test.
    with (
        TemporaryDirectory(dir="/tmp") as root,
        envs.SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE.override(root + "/{device_uuid}.sock"),
        envs.SGLANG_WEIGHT_CACHE_READY_TEMPLATE.override(root + "/{device_uuid}.ready"),
    ):
        ready = [
            Path(get_ready_path(current_platform.get_device_uuid(i)))
            for i in range(tp_size)
        ]
        proc = subprocess.Popen(
            [sys.executable, "-m", "sglang.srt.weight_cache.daemon", *args]
        )
        try:
            deadline = time.monotonic() + DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH
            while not all(p.exists() for p in ready):
                if proc.poll() is not None:
                    raise RuntimeError(f"Daemon exited with code {proc.returncode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Waiting for {[p for p in ready if not p.exists()]}"
                    )
                time.sleep(1)
            yield
        finally:
            if proc.poll() is None:
                # Let the launcher reap the worker group before testing its replacement.
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    kill_process_tree(proc.pid)
                    proc.wait(timeout=10)


def _rank_state(rank):
    """Compare the layout and bytes actually served to a client, excluding padding."""
    path = get_socket_path(current_platform.get_device_uuid(rank))
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(30)
        sock.connect(path)
        send_msg(sock, {"type": "query_config"})
        config = recv_msg(sock)["config"]
        assert config["tp_rank"] == rank

    with torch.cuda.device(rank), socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(30)
        sock.connect(path)
        send_msg(
            sock,
            {
                "type": "fetch_state",
                "protocol_version": PROTOCOL_VERSION,
                "config": config,
            },
        )
        response = recv_msg(sock)
        assert response["status"] == "ok" and response["transport_backend"] == "vmm_fd"
        backend = VmmFdTransportBackend()
        try:
            backend.recv_fetch_state_response(sock, response)
            layout = VmmLayout(
                alloc_sizes=response["allocation_sizes"], entries=response["entries"]
            )
            # Hash independently of the store and its digest implementation.
            digests = {
                key: hashlib.sha256(view.cpu().numpy()).digest()
                for key, view in backend.storage_views(layout).items()
            }
            assert digests, f"Rank {rank} served no weight bytes"
            print(f"Rank {rank}: {len(layout.entries)} tensors, {len(digests)} slots")
            return layout, digests
        finally:
            backend.close()


def _generate(model, tp_size, *, client):
    """Run the same greedy requests in a fresh engine for each load path."""
    url = f"http://127.0.0.1:{find_available_port(30000)}"
    args = [
        "--tp-size",
        str(tp_size),
        "--max-total-tokens",
        "4096",
        "--disable-flashinfer-autotune",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--cuda-graph-backend-decode",
        "disabled",
    ]
    if client:
        args.extend(
            ["--weight-cache-mode", "client", "--weight-cache-transport", "vmm_fd"]
        )
    with TemporaryFile(mode="w+") as stdout, TemporaryFile(mode="w+") as stderr:
        proc = popen_launch_server(
            str(model),
            url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
            return_stdout_stderr=(stdout, stderr),
        )
        try:
            response = requests.post(
                url + "/generate",
                json={
                    "text": ["The capital of France is", "The future of AI is"],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 16,
                        "ignore_eos": True,
                    },
                },
                timeout=120,
            )
            response.raise_for_status()
            tokens = [item["output_ids"] for item in response.json()]
            assert len(tokens) == 2 and all(len(ids) == 16 for ids in tokens)
        finally:
            terminate_and_kill_process_tree(proc)
        if client:
            # The client may fall back to a checkpoint if its daemon is absent.
            stdout.seek(0)
            stderr.seek(0)
            logs = stdout.read() + stderr.read()
            for marker in ("vmm_fd: mapped", "Loaded model via IPC"):
                hits = logs.count(marker)
                assert hits == tp_size, (
                    f"Expected {tp_size} {marker!r} lines, got {hits}"
                )
            assert "falling back to disk load" not in logs
        return tokens


def _check_incomplete_archive(archive):
    """Damage only the last rank. Even a healthy sibling must never serve."""
    index = json.loads((archive / "index.json").read_text())
    (archive / "shards" / index["shards"][-1]).unlink()
    with (
        TemporaryDirectory(dir="/tmp") as root,
        envs.SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE.override(root + "/{device_uuid}.sock"),
        envs.SGLANG_WEIGHT_CACHE_READY_TEMPLATE.override(root + "/{device_uuid}.ready"),
    ):
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "sglang.srt.weight_cache.daemon",
                "--weight-cache-import",
                archive.as_uri(),
                "--timeout",
                "90",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
        assert result.returncode != 0, result.stdout
        assert "Missing or damaged archive metadata" in result.stdout, result.stdout
        assert "Listening on" not in result.stdout, result.stdout
        assert not list(Path(root).glob("*.ready"))
        print("PASS: incomplete archive rejected before serving")


def run(model_path, tp_size):
    source = Path(model_path).resolve()
    if not source.is_dir():
        source = Path(snapshot_download(model_path))

    with TemporaryDirectory() as tmp:
        # Hide the model during import without touching the original checkpoint.
        model = Path(tmp) / "model"
        model.mkdir()
        for item in source.iterdir():
            (model / item.name).symlink_to(item)
        archive = Path(tmp) / "archive"
        uri = archive.as_uri()
        reference = _generate(model, tp_size, client=False)
        with _daemon(
            tp_size,
            "--model-path",
            str(model),
            "--tp-size",
            str(tp_size),
            "--weight-cache-transport",
            "vmm_fd",
            "--disable-flashinfer-autotune",
            "--weight-cache-export",
            uri,
        ):
            original = [_rank_state(rank) for rank in range(tp_size)]
            tokens = _generate(model, tp_size, client=True)
            assert tokens == reference, f"Source tokens differ: {tokens} vs {reference}"

        hidden = model.rename(Path(tmp) / "hidden")
        with _daemon(tp_size, "--weight-cache-import", uri):
            for rank, (layout, digests) in enumerate(original):
                restored, actual = _rank_state(rank)
                assert restored == layout, f"Rank {rank} changed VMM layout"
                assert actual == digests, f"Rank {rank} changed weight bytes"
            # The engine still needs its tokenizer, config and checkpoint identity.
            hidden.rename(model)
            tokens = _generate(model, tp_size, client=True)
            assert tokens == reference, (
                f"Imported tokens differ: {tokens} vs {reference}"
            )
        if tp_size > 1:
            _check_incomplete_archive(archive)
        print(
            f"PASS: TP={tp_size} archive bootstrap, VMM layout, bytes and greedy tokens"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--tp-size", type=int, default=1)
    args = parser.parse_args()
    run(args.model_path, args.tp_size)
