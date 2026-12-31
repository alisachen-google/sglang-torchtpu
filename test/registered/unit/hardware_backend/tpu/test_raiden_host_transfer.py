"""Host pull-serve API and completion ownership at the native Raiden boundary."""

from __future__ import annotations

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import raiden_transfer
from sglang_tpu.raiden_transfer import RaidenKVTransfer
from sglang_tpu.testing.decode_dram_offload import (
    FakeHostTransfer,
    FakeNativeManager,
    RaidenHostTransferFixture,
    _bare_decode_manager,
    native_report,
    with_offload,
)

register_cpu_ci(est_time=7, suite="base-a-test-cpu")


class TestRaidenHostTransfer(RaidenHostTransferFixture, CustomTestCase):
    def _channel(self, *reads):
        channel = with_offload(_bare_decode_manager()).dram_offload_channel
        for req_id, owner in reads:
            self.assertTrue(
                channel._start_read(req_id, 11, "10.0.0.2:9000", [1], [2], owner)
            )
        return channel

    def test_one_native_drain_per_owner_and_pass(self):
        other = RaidenKVTransfer.__new__(RaidenKVTransfer)
        other._mgr = FakeNativeManager()
        other._host_transfers = {}
        other._withdrawn = set()
        channel = self._channel(
            ("a", self.transfer), ("b", other), ("c", self.transfer), ("d", other)
        )
        self.native.reports.extend(
            [native_report(), native_report(received=["a", "c"])]
        )
        other._mgr.reports.extend(
            [native_report(received=["d"]), native_report(failed=["b"])]
        )
        channel.drain_host_reads()
        self.assertEqual(channel.pending_host_reads_locked(), ["a", "b", "c"])
        self.assertTrue(channel.poll_host_reads(["d"]))
        self.assertEqual(len(self.native.reports), 1)
        self.assertEqual(len(other._mgr.reports), 1)
        with self.assertLogs(raiden_transfer.logger, level="WARNING"):
            channel.drain_host_reads()
        self.assertTrue(channel.poll_host_reads(["a", "c"]))
        self.assertFalse(channel.poll_host_reads(["b"]))
        self.assertEqual(channel.pending_host_reads_locked(), [])
        self.assertEqual(self.transfer._host_transfers, {})
        self.assertEqual(other._host_transfers, {})

    def test_scalar_calls_always_refresh_and_never_reuse_a_pass(self):
        self.transfer.register_read("a", 1, [0])
        self.native.reports.extend(
            [native_report(), native_report(), native_report(sent=["a"])]
        )
        token = object()
        self.assertIsNone(self.transfer.poll_transfer_in_pass("a", token))
        with self.assertLogs(raiden_transfer.logger, level="INFO") as log:
            self.assertIsNone(self.transfer.poll_transfer_in_pass("a", token))
            self.assertIsNone(self.transfer.poll_transfer_in_pass("a", token))
        self.assertEqual(len(log.records), 1)
        self.assertEqual(len(self.native.reports), 2)
        self.assertIsNone(self.transfer.poll_transfer("a"))
        self.assertEqual(self.transfer.poll_transfer("a"), "sent")
        self.transfer.forget_transfer("a")

    def test_cached_first_read_does_not_suppress_poll(self):
        channel = self._channel(("a", self.transfer), ("b", self.transfer))
        self.native.reports.extend(
            [native_report(received=["a"]), native_report(received=["b"])]
        )
        self.assertEqual(self.transfer.poll_transfer("a"), "received")
        channel.drain_host_reads()
        self.assertTrue(channel.poll_host_reads(["a", "b"]))
        self.assertFalse(self.native.reports)

    def test_exception_does_not_hide_sibling_or_forget_active_read(self):
        channel = self._channel(("a", self.transfer), ("b", self.transfer))
        with (
            patch.object(
                self.native,
                "poll_stats_with_details",
                side_effect=[
                    RuntimeError("poll failed"),
                    native_report(received=["a", "b"]),
                ],
            ) as poll,
            self.assertLogs(level="WARNING"),
        ):
            channel.drain_host_reads()
        self.assertEqual(poll.call_count, 2)
        self.assertEqual(channel.pending_host_reads_locked(), ["a"])
        self.assertIn("a", self.transfer._host_transfers)
        channel.drain_host_reads()
        self.assertTrue(channel.poll_host_reads(["a", "b"]))
        self.assertEqual(channel._poll_failing_since, {})

    def test_scalar_only_owner_and_late_report(self):
        other = FakeHostTransfer()
        channel = self._channel(
            ("a", self.transfer), ("b", other), ("c", self.transfer)
        )
        other.complete("received")
        self.native.reports.extend([native_report(), native_report(received=["c"])])
        channel.drain_host_reads()
        self.assertTrue(channel.poll_host_reads(["b"]))
        self.assertEqual(channel.pending_host_reads_locked(), ["a", "c"])
        channel.drain_host_reads()
        self.assertTrue(channel.poll_host_reads(["c"]))
        self.assertEqual(channel.pending_host_reads_locked(), ["a"])
        self.native.reports.append(native_report(received=["a"]))
        channel.drain_host_reads()
        self.assertTrue(channel.poll_host_reads(["a", "b", "c"]))

    def test_host_domains_and_named_landings_reach_native_api(self) -> None:
        """The native API defaults to device DMA; the wrapper always names
        the host memory domain."""
        self.transfer.register_read("send", 11, [1, 3])
        self.assertEqual(self.native.registered, ("send", 11, [1, 3], "host"))
        self.transfer.start_read("recv", 12, "10.0.0.2:9000", [1, 3], [5, 6])
        self.assertEqual(
            self.native.started,
            ("recv", 12, "10.0.0.2:9000", [1, 3], [5, 6], "host", 4),
        )
        self.assertIsNone(self.transfer.poll_transfer("send"))
        self.assertIsNone(self.transfer.poll_transfer("recv"))

    def test_withdrawn_read_expires_without_a_failure_line(self) -> None:
        """A registration no peer will start expires at raiden's deadline; that
        report must not be logged as a failed transfer, while another read's
        failure in the same report still is."""
        self.transfer.register_read("7#px", 11, [1])
        self.transfer.register_read("8#px", 12, [2])
        self.transfer.withdraw_read("7#px")
        self.native.reports.append(native_report(failed=["7#px", "8#px"]))
        with self.assertLogs(raiden_transfer.logger, level="INFO") as logs:
            self.assertEqual(self.transfer.poll_transfer("8#px"), "failed")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("8#px", logs.output[0])
        self.assertNotIn("7#px", self.transfer._host_transfers)
        self.assertEqual(self.transfer._withdrawn, set())

    def test_withdrawn_read_the_peer_did_pull_is_logged(self) -> None:
        """A peer that reads pages it had given up may have read pages that
        were handed out again; the report is the only trace of it."""
        self.transfer.register_read("7#px", 11, [1])
        self.transfer.register_read("8#px", 12, [2])
        self.transfer.withdraw_read("7#px")
        self.native.reports.append(native_report(sent=["7#px"]))
        with self.assertLogs(raiden_transfer.logger, level="WARNING") as logs:
            self.assertIsNone(self.transfer.poll_transfer("8#px"))
        self.assertIn("7#px", logs.output[0])
        self.assertNotIn("7#px", self.transfer._host_transfers)

    def test_victim_listener_uses_existing_pool_and_positive_port(self) -> None:
        """Zero disables host pull-serve in the native Python constructor."""
        calls = []

        def manager_factory(caches, **kwargs):
            calls.append((caches, kwargs))
            return self.native

        native_module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        native_module.KVCacheManager = manager_factory
        buffer = SimpleNamespace(shape=(8, 4), nbytes=64)
        pool = SimpleNamespace(
            layer_num=1,
            start_layer=0,
            page_size=64,
            page_buffers=lambda: [buffer],
        )
        with (
            patch.dict(sys.modules, {native_module.__name__: native_module}),
            patch.dict(
                "os.environ", {"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "1"}
            ),
            patch(
                "sglang_tpu.raiden_transfer.host_control_port_candidates",
                lambda: iter([12345]),
            ),
        ):
            transfer = RaidenKVTransfer(pool, num_host_pages=8)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0][0][0], buffer)
        self.assertEqual(calls[0][1]["host_blocks_to_allocate"], 8)
        self.assertEqual(calls[0][1]["local_control_port"], 12345)
        self.assertEqual(calls[0][1]["parallelism"], 4)
        self.assertGreater(calls[0][1]["timeout_s"], 0)
        self.assertEqual(transfer.host_control_address("10.0.0.2"), "10.0.0.2:12345")


class TestHostControlPortRace(RaidenHostTransferFixture, CustomTestCase):
    """The native constructor binds the host pool's control port; a port picked
    as free can be taken by then. The engine tries the next candidate instead
    of dying at start (seen live: StartControlServer failed to bind)."""

    def _build(self, candidates, taken=(), fail=None):
        calls = []
        taken = set(taken)

        def manager_factory(caches, **kwargs):
            port = kwargs["local_control_port"]
            calls.append(port)
            if port in taken:
                raise RuntimeError(
                    "INTERNAL: StartControlServer: Failed to bind gRPC control "
                    f"server on [::]:{port}"
                )
            if fail is not None and port == fail:
                raise RuntimeError("something else")
            return self.native

        native_module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        native_module.KVCacheManager = manager_factory
        buffer = SimpleNamespace(shape=(8, 4), nbytes=64)
        pool = SimpleNamespace(
            layer_num=1, start_layer=0, page_size=64, page_buffers=lambda: [buffer]
        )
        with (
            patch.dict(sys.modules, {native_module.__name__: native_module}),
            patch.dict(
                "os.environ", {"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "1"}
            ),
            patch(
                "sglang_tpu.raiden_transfer.host_control_port_candidates",
                lambda: iter(candidates),
            ),
        ):
            transfer = RaidenKVTransfer(pool, num_host_pages=8)
        return transfer, calls

    def test_a_taken_port_is_skipped_for_the_next_candidate(self) -> None:
        transfer, calls = self._build([31384, 40001], taken={31384})
        self.assertEqual(calls, [31384, 40001])
        self.assertEqual(transfer.host_control_address("10.0.0.2"), "10.0.0.2:40001")

    def test_every_candidate_taken_names_them(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"tried \[1, 2\]"):
            self._build([1, 2], taken={1, 2})

    def test_other_constructor_errors_propagate(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "something else"):
            self._build([1, 2], fail=1)

    def test_candidates_start_above_the_raiden_kv_ports_then_free_ports(self) -> None:
        with (
            patch(
                "sglang_tpu.raiden_transfer.get_free_port", side_effect=[50001, 50002]
            ),
            patch(
                "sglang_tpu.raiden_transfer.get_tensor_model_parallel_rank",
                return_value=3,
            ),
            patch.object(raiden_transfer, "_host_pools_built", 0),
        ):
            ports = list(raiden_transfer.host_control_port_candidates())
        base = 31000 + raiden_transfer.HOST_POOL_CONTROL_PORT_OFFSET
        self.assertEqual(ports, [base + 3 * 2, 50001, 50002])
        self.assertGreater(ports[0], 31000 + 8 * 6)
        self.assertLess(base + 7 * 2 + 1, 32768)

    def test_each_stage_of_a_single_host_pipeline_gets_its_own_ports(self) -> None:
        """Every stage is TP rank 0 on the same host; without the stage in the
        port they would all ask for the same two."""
        ports = set()
        for stage in range(8):
            with (
                patch(
                    "sglang_tpu.raiden_transfer.get_tensor_model_parallel_rank",
                    return_value=0,
                ),
                patch(
                    "sglang_tpu.raiden_transfer._pipeline_stage_offset",
                    return_value=stage,
                ),
                patch.object(raiden_transfer, "_host_pools_built", 0),
            ):
                for _ in range(raiden_transfer.HOST_POOLS_PER_RANK):
                    ports.add(next(raiden_transfer.host_control_port_candidates()))
        self.assertEqual(len(ports), 8 * raiden_transfer.HOST_POOLS_PER_RANK)
        self.assertLess(max(ports), 32768)

    def test_each_host_pool_of_a_rank_gets_its_own_port(self) -> None:
        """The native server binds a port another manager of the process already
        serves; a hybrid model's full and window pools must not share one."""
        with (
            patch("sglang_tpu.raiden_transfer.get_free_port", return_value=50001),
            patch(
                "sglang_tpu.raiden_transfer.get_tensor_model_parallel_rank",
                return_value=1,
            ),
            patch.object(raiden_transfer, "_host_pools_built", 0),
        ):
            firsts = [
                next(raiden_transfer.host_control_port_candidates()) for _ in range(3)
            ]
        base = 31000 + raiden_transfer.HOST_POOL_CONTROL_PORT_OFFSET
        self.assertEqual(firsts, [base + 2, base + 3, 50001])


# ---- Lower-priority cases: less common paths, wire round trips, wording ----


class TestRaidenHostTransferExtra(RaidenHostTransferFixture, CustomTestCase):
    def test_poll_keeps_other_victims_terminal_reports(self) -> None:
        """Draining a manager for A must not steal B's one-shot completion."""
        self.transfer.register_read("a", 1, [1])
        self.transfer.start_read("b", 2, "peer:9000", [1], [2])
        self.native.reports.append(native_report(sent=["a"], received=["b"]))
        self.assertEqual(self.transfer.poll_transfer("a"), "sent")
        self.assertEqual(self.transfer.poll_transfer("b"), "received")
        self.assertEqual(self.transfer.poll_transfer("a"), "sent")
        self.transfer.forget_transfer("a")
        self.assertNotIn("a", self.transfer._host_transfers)
        self.assertEqual(self.transfer.poll_transfer("b"), "received")

    def test_control_address_uses_advertised_host_and_control_port(self) -> None:
        self.assertEqual(
            self.transfer.host_control_address("10.0.0.2"), "10.0.0.2:12345"
        )
        self.assertEqual(
            self.transfer.host_control_address("2001:db8::1"),
            "[2001:db8::1]:12345",
        )


if __name__ == "__main__":
    unittest.main()
