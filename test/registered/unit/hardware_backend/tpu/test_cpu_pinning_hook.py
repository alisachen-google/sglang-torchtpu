"""CPU checks of where the scheduler main-thread pinning hook places threads."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import cpu_pinning

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MAIN_TID = 100
RANK_CPUS = {14, 15, 16, 126, 127, 128}


class TestCpuPinningHook(CustomTestCase):
    def setUp(self):
        patcher = mock.patch.object(cpu_pinning, "_other_cpus", None)
        patcher.start()
        self.addCleanup(patcher.stop)

        self.copy = mock.patch.object(cpu_pinning, "_result_copy_cpus", None)
        self.copy.start()
        self.addCleanup(self.copy.stop)

    def _run(
        self,
        allowed=RANK_CPUS,
        cpu_count=224,
        enabled=True,
        later_thread=False,
        mode=None,
        copier=True,
        late_copy=False,
    ):
        placed = {}
        scheduler = SimpleNamespace(
            disaggregation_mode=mode,
            scheduler_extension=SimpleNamespace(
                result_copier=object() if copier else None
            ),
        )
        patches = [
            mock.patch.object(
                cpu_pinning.threading,
                "enumerate",
                return_value=[SimpleNamespace(name="result-copy_0", native_id=101)],
            ),
            mock.patch.object(
                cpu_pinning.os,
                "sched_getaffinity",
                return_value=set(allowed),
                create=True,
            ),
            mock.patch.object(cpu_pinning.os, "cpu_count", return_value=cpu_count),
            mock.patch.object(
                cpu_pinning.os, "listdir", return_value=["100", "101", "102"]
            ),
            mock.patch.object(
                cpu_pinning.os,
                "sched_setaffinity",
                side_effect=lambda tid, cpus: placed.__setitem__(tid, set(cpus)),
                create=True,
            ),
            mock.patch.object(
                cpu_pinning.threading, "get_native_id", return_value=MAIN_TID
            ),
            mock.patch.object(
                cpu_pinning, "_core_of", side_effect=lambda c: {c, c + 112}
            ),
        ]
        with tpu_envs.SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING.override(enabled):
            for p in patches:
                p.start()
            try:
                cpu_pinning.pin_scheduler_main_thread(scheduler)
                if late_copy:
                    placed.clear()
                    cpu_pinning.pin_result_copy_thread()
                if later_thread:
                    placed.clear()
                    cpu_pinning.keep_off_main_core()
            finally:
                for p in patches:
                    p.stop()
        return placed

    def test_warm_decode_copier_owns_a_physical_core(self):
        self.assertEqual(
            self._run(mode=DisaggregationMode.DECODE),
            {0: {14}, 101: {15}, 102: {16, 128}},
        )

    def test_lazy_copier_gets_the_same_core(self):
        self.assertEqual(
            self._run(mode=DisaggregationMode.DECODE, late_copy=True), {0: {15}}
        )

    def test_other_late_threads_leave_both_reserved_cores(self):
        self.assertEqual(
            self._run(mode=DisaggregationMode.DECODE, later_thread=True),
            {0: {16, 128}},
        )

    def test_no_decode_copier_leaves_the_extra_core_shared(self):
        placed = self._run(mode=DisaggregationMode.DECODE, copier=False)
        self.assertEqual(placed[101], placed[102])
        self.assertEqual(placed[101], {15, 16, 127, 128})

    def test_prefill_copier_stays_with_other_threads(self):
        placed = self._run(mode=DisaggregationMode.PREFILL)
        self.assertEqual(placed[101], {15, 16, 127, 128})
        self.assertEqual(placed[101], placed[102])

    def test_two_cores_leave_a_shared_background_core(self):
        placed = self._run(mode=DisaggregationMode.DECODE, allowed={14, 15, 126, 127})
        self.assertEqual(placed, {0: {14}, 101: {15, 127}, 102: {15, 127}})

    def test_one_core_cannot_pin_the_lazy_copier(self):
        self.assertEqual(
            self._run(
                mode=DisaggregationMode.DECODE, allowed={14, 126}, late_copy=True
            ),
            {},
        )

    def test_disabled_decode_pinning_leaves_copier_untouched(self):
        self.assertEqual(
            self._run(mode=DisaggregationMode.DECODE, enabled=False, late_copy=True),
            {},
        )

    def test_copy_core_does_not_widen_asymmetric_cpu_mask(self):
        placed = self._run(mode=DisaggregationMode.DECODE, allowed={14, 16, 127})
        self.assertEqual(placed, {0: {14}, 101: {16}, 102: {127}})

    def test_main_thread_gets_a_core_of_its_own(self):
        placed = self._run()
        self.assertEqual(placed[0], {14})
        self.assertEqual(placed[101], {15, 16, 127, 128})
        self.assertEqual(placed[102], {15, 16, 127, 128})
        self.assertNotIn(MAIN_TID, placed)

    def test_thread_started_after_pinning_leaves_the_main_core(self):
        """A thread created by the pinned main thread inherits its single CPU;
        keep_off_main_core moves it to the other threads' CPUs."""
        self.assertEqual(self._run(later_thread=True), {0: {15, 16, 127, 128}})

    def test_later_thread_untouched_without_pinning(self):
        self.assertEqual(self._run(enabled=False, later_thread=True), {})

    def test_off_by_default(self):
        self.assertEqual(self._run(enabled=False), {})

    def test_skipped_without_a_per_rank_cpu_set(self):
        self.assertEqual(self._run(allowed=set(range(224))), {})


if __name__ == "__main__":
    unittest.main()
