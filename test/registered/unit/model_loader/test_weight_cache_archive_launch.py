# SPDX-License-Identifier: Apache-2.0
"""The standalone archive path never resolves a checkpoint or serves partial TP."""

import contextlib
import io
import unittest
from unittest.mock import Mock, call, patch

from sglang.srt.weight_cache import daemon
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestArchiveLaunch(unittest.TestCase):
    def test_archive_supplies_tp_but_placement_stays_local(self):
        with (
            patch("sglang.srt.weight_cache.archive.StoreImporter") as importer,
            patch.object(daemon, "current_platform") as platform,
            patch.object(daemon.torch.cuda, "device_count", return_value=4),
            patch.object(daemon, "launch_weight_cache_daemons") as launch,
            patch("sglang.srt.server_args.prepare_server_args") as resolve,
        ):
            importer.return_value.tp_size = 2
            platform.is_cuda.return_value = True
            daemon.main(
                ["--weight-cache-import", "file:///archive", "--base-gpu-id", "2"]
            )
            resolve.assert_not_called()
            importer.assert_called_once_with("file:///archive")
            config = launch.call_args.args[0]
            self.assertEqual(config.tp_size, 2)
            self.assertEqual(config.ready.parties, 2)
            self.assertEqual(config.base_gpu_id, 2)

    def test_refuse_ambiguous_archive_launches(self):
        for conflict in (
            "--weight-cache-export",
            "--tp-rank",
            "--tp-size",
            "--model-path",
        ):
            with (
                self.subTest(flag=conflict),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as caught,
            ):
                daemon.main(["--weight-cache-import", "archive", conflict, "1"])
            self.assertEqual(caught.exception.code, 2)

    def test_all_ranks_finish_before_serving(self):
        for failure in (None, "load", "wait"):
            with (
                self.subTest(failure=failure),
                patch.object(daemon, "WeightCacheDaemon") as worker,
                patch("sglang.srt.utils.kill_itself_when_parent_died"),
            ):
                actions = Mock()
                worker.return_value = actions
                config = daemon._ArchiveLaunch(Mock(), actions.ready, 0, 1)
                if failure:
                    operation = (
                        actions.load if failure == "load" else actions.ready.wait
                    )
                    operation.side_effect = RuntimeError("invalid shard")
                    with self.assertRaisesRegex(RuntimeError, "invalid shard"):
                        daemon.run_weight_cache_daemon(config, 0, 0, 0)
                    actions.serve.assert_not_called()
                    actions.ready.abort.assert_called_once()
                    actions.shutdown.assert_called_once()
                else:
                    daemon.run_weight_cache_daemon(config, 0, 0, 0)
                    self.assertEqual(
                        actions.mock_calls,
                        [call.load(), call.ready.wait(), call.serve(), call.shutdown()],
                    )


if __name__ == "__main__":
    unittest.main()
