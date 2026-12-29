# SPDX-License-Identifier: Apache-2.0
"""Give each scheduler's main thread a physical core of its own (opt-in).

Why: TP ranks step in lockstep, so the slowest rank's host paces every chip. The
     scheduler's other threads float over the rank's CPUs; one landing on the main
     thread's core or its SMT sibling slows that rank's launches for the whole run.
How: BEFORE Scheduler.run_event_loop (init and warmup done, threads started); pin
     the main thread to one CPU of the rank's set and move the process's other
     threads off that physical core. SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING gates it;
     it needs the per-rank CPU set of SGLANG_SET_CPU_AFFINITY.
     A PD decoder can reserve a second physical core for result copies if
     at least one other physical core remains for transfer and PJRT workers.
Upstream PR or issue: none.
Remove when: core pins the scheduler main thread itself.
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

# The CPUs the pinned main thread leaves to the scheduler's other threads; None
# until pinning runs.
_other_cpus: set[int] | None = None
_result_copy_cpus: set[int] | None = None


def _core_of(cpu: int) -> set[int]:
    path = f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    try:
        with open(path) as f:
            text = f.read().strip()
    except OSError:
        return {cpu}
    cpus: set[int] = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def bind_rank_cpu_set(original_fn, gpu_id: int):
    """Why: TPU ranks bind one chip at index 0; all pass gpu_id 0 and share one CPU set.
    How: AROUND set_gpu_proc_affinity; pass tp_rank modulo the TP ranks per host.
    Upstream PR or issue: none.
    Remove when: core keys SGLANG_SET_CPU_AFFINITY's set on the host-local rank.
    """
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    tp_size_per_node = parallel.tp_size // max(parallel.nnodes // parallel.pp_size, 1)
    return original_fn(parallel.tp_rank % tp_size_per_node)


def keep_off_main_core() -> None:
    """Move the calling thread to the other threads' CPUs. A thread started after
    pinning inherits its creator's mask, which is the main thread's core."""
    if _other_cpus is not None:
        try:
            os.sched_setaffinity(0, _other_cpus)
        except OSError:
            pass


def pin_result_copy_thread() -> None:
    """Place the lazy result-copy worker when the executor starts."""
    if _result_copy_cpus is None:
        keep_off_main_core()
        return
    try:
        os.sched_setaffinity(0, _result_copy_cpus)
    except OSError:
        keep_off_main_core()


def _copy_core(scheduler, rest: set[int]) -> set[int] | None:
    """Reserve one physical core only for decoders using asynchronous copies."""
    from sglang.srt.disaggregation.mode import DisaggregationMode

    if getattr(scheduler, "disaggregation_mode", None) is not DisaggregationMode.DECODE:
        return None
    if scheduler.scheduler_extension.result_copier is None:
        return None
    siblings = rest & _core_of(min(rest))
    # Keep the two-core case shared. Both the copier and the other threads
    # need a CPU outside the scheduler core.
    if not siblings or siblings == rest:
        return None
    return siblings


def pin_scheduler_main_thread(scheduler, *args, **kwargs) -> None:
    global _other_cpus, _result_copy_cpus
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING.get() or not hasattr(
        os, "sched_getaffinity"
    ):
        return
    allowed = os.sched_getaffinity(0)
    if len(allowed) >= (os.cpu_count() or 0):
        return
    main_cpu = min(allowed)
    rest = allowed - _core_of(main_cpu)
    if not rest:
        return
    copy_core = _copy_core(scheduler, rest)
    copy_tids = set()
    if copy_core:
        rest -= copy_core
        # Python versions before 3.14 need not expose the executor's name
        # in /proc. Identify any worker started during warmup in Python.
        copy_tids = {
            t.native_id
            for t in threading.enumerate()
            if t.name.startswith("result-copy_")
        }
    _other_cpus = rest
    _result_copy_cpus = {min(copy_core)} if copy_core else None
    main_tid = threading.get_native_id()
    for tid in os.listdir("/proc/self/task"):
        if int(tid) != main_tid:
            target = rest
            if _result_copy_cpus and int(tid) in copy_tids:
                target = _result_copy_cpus
            try:
                os.sched_setaffinity(int(tid), target)
            except OSError:
                pass
    os.sched_setaffinity(0, {main_cpu})
    logger.info(
        "Scheduler main thread pinned to CPU %d, result-copy CPU %s, "
        "other threads on %d CPUs",
        main_cpu,
        min(copy_core) if copy_core else "shared",
        len(rest),
    )
    return
