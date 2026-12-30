# SPDX-License-Identifier: Apache-2.0
"""Unit tests for last-visiting-query-block KV writeback scheduling in batched_rpa."""

import contextlib
import importlib.util
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import pallas_export

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)


@contextlib.contextmanager
def _tpu7x_cpu_context():
    import jax

    with (
        mock.patch.object(jax, "default_backend", return_value="tpu"),
        mock.patch.object(
            pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        yield


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestBatchedRpaPrefixWritebackOrdering(CustomTestCase):
    def test_schedule_writes_back_on_last_visiting_q_block(self):
        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.attention.pallas.batched_rpa import configs, schedule

        with _tpu7x_cpu_context():
            for sliding_window, q_lens, prefix_lens in (
                (None, [768, 1024], [40, 300]),
                (2048, [4096, 4096], [510, 511]),
            ):
                with self.subTest(
                    sliding_window=sliding_window, prefix_lens=prefix_lens
                ):
                    num_seqs = 4
                    q_arr = np.zeros(num_seqs, dtype=np.int32)
                    kv_arr = np.zeros(num_seqs, dtype=np.int32)
                    q_arr[:2] = q_lens
                    kv_arr[:2] = np.asarray(prefix_lens) + np.asarray(q_lens)
                    cu_q = np.zeros(num_seqs + 1, dtype=np.int32)
                    cu_q[1:] = np.cumsum(q_arr)
                    dist = np.array([2, 2, 2], dtype=np.int32)

                    cfgs = configs.RpaConfigs(
                        model=configs.ModelConfigs(
                            num_q_heads=8,
                            num_kv_heads=1,
                            head_dim=128,
                            sliding_window=sliding_window,
                            sm_scale=128**-0.5,
                            soft_cap=None,
                            mask_value=-1e30,
                        ),
                        serve=configs.ServingConfigs(
                            num_seqs=num_seqs,
                            num_page_indices=num_seqs * 64,
                            total_q_tokens=int(q_arr.sum()),
                            dtype_q=jnp.dtype(jnp.bfloat16),
                            dtype_kv=jnp.dtype(jnp.bfloat16),
                            dtype_out=jnp.dtype(jnp.bfloat16),
                            page_size=128,
                            scale_q=None,
                            scale_k=None,
                            scale_v=None,
                            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                        ),
                        block=configs.BlockSizes(
                            bq_sz=512, bq_c_sz=512, bkv_sz=512, batch_size=1, n_buffer=3
                        ),
                        mode=configs.RpaCase.MIXED,
                        vmem_limit_bytes=64 * 1024 * 1024,
                    )
                    sched = schedule.generate_rpa_metadata(
                        jnp.asarray(cu_q),
                        jnp.asarray(kv_arr),
                        jnp.asarray(dist),
                        cfgs=cfgs,
                        interpret=True,
                    )
                    actual_steps = int(np.asarray(sched.actual_steps)[0])
                    s_idx = np.asarray(sched.s_idx.data).reshape(-1, 1)[
                        :actual_steps, 0
                    ]
                    q_idx = np.asarray(sched.q_idx.data).reshape(-1, 1)[
                        :actual_steps, 0
                    ]
                    k_idx = np.asarray(sched.k_idx.data).reshape(-1, 1)[
                        :actual_steps, 0
                    ]
                    do_wb = np.asarray(sched.do_writeback.data).reshape(-1, 1)[
                        :actual_steps, 0
                    ]

                    visits: dict[tuple[int, int], list[tuple[int, int]]] = {}
                    for step in range(actual_steps):
                        s, q, k, wb = (
                            int(s_idx[step]),
                            int(q_idx[step]),
                            int(k_idx[step]),
                            int(do_wb[step]),
                        )
                        if s >= 0:
                            visits.setdefault((s, k), []).append((q, wb))

                    for (s, k), q_wb_pairs in visits.items():
                        has_new = (k + 1) * 512 > prefix_lens[s] and k * 512 < kv_arr[s]
                        wb_qs = [q for q, wb in q_wb_pairs if wb == 1]
                        if has_new:
                            last_visiting_q = max(q for q, _ in q_wb_pairs)
                            self.assertEqual(
                                wb_qs,
                                [last_visiting_q],
                                f"seq={s} k_idx={k} visits={q_wb_pairs}",
                            )
                        else:
                            self.assertEqual(wb_qs, [])

    def test_grouped_swa_pages_cover_the_window_and_write_once(self):
        import dataclasses

        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.attention.pallas.batched_rpa import configs, schedule

        # Mixed lengths include each nonzero page phase, an aligned row,
        # a short prefix and a sub-page prefix. Keep the last slots empty.
        prefix = [2304, 2560, 2816, 3072, 768, 3071]
        lengths = [3585, 1025, 512, 255, 129, 1]
        n, pages = 8, 32
        q = np.zeros(n, dtype=np.int32)
        q[: len(lengths)] = lengths
        kv = q.copy()
        kv[: len(prefix)] += prefix
        cu = np.cumsum([0, *q], dtype=np.int32)
        with _tpu7x_cpu_context():
            cfg = configs.RpaConfigs(
                model=configs.ModelConfigs(
                    num_q_heads=16,
                    num_kv_heads=2,
                    head_dim=64,
                    sliding_window=2048,
                    sm_scale=64**-0.5,
                    soft_cap=None,
                    mask_value=-1e30,
                ),
                serve=configs.ServingConfigs(
                    num_seqs=n,
                    num_page_indices=n * pages,
                    total_q_tokens=8192,
                    dtype_q=jnp.dtype(jnp.bfloat16),
                    dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
                    dtype_out=jnp.dtype(jnp.bfloat16),
                    page_size=256,
                    scale_q=None,
                    scale_k=1.0,
                    scale_v=1.0,
                    kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                    kv_cache_row0=0,
                    skip_zero_roll_stitch=True,
                ),
                block=configs.BlockSizes(
                    bq_sz=512,
                    bq_c_sz=128,
                    bkv_sz=1024,
                    batch_size=1,
                    n_buffer=3,
                ),
                mode=configs.RpaCase.MIXED,
                vmem_limit_bytes=64 * 1024 * 1024,
            )
            self.assertTrue(schedule.use_swa_page_phase(cfg))
            for changes in (
                dict(kv_cache_row0=None),
                dict(cp_group_size=2),
                dict(cache_only=True),
                dict(skip_kv_write=True),
                dict(page_size=1),
            ):
                with self.subTest(**changes):
                    other = dataclasses.replace(
                        cfg, serve=dataclasses.replace(cfg.serve, **changes)
                    )
                    self.assertFalse(schedule.use_swa_page_phase(other))
            for sw in (None, 1536):
                other = dataclasses.replace(
                    cfg, model=dataclasses.replace(cfg.model, sliding_window=sw)
                )
                self.assertFalse(schedule.use_swa_page_phase(other))
            for bq, bkv in ((512, 256), (1024, 512)):
                other = dataclasses.replace(
                    cfg, block=dataclasses.replace(cfg.block, bq_sz=bq, bkv_sz=bkv)
                )
                self.assertFalse(schedule.use_swa_page_phase(other))
            sched = schedule.generate_rpa_metadata(
                jnp.asarray(cu),
                jnp.asarray(kv),
                jnp.array([len(lengths)] * 3, jnp.int32),
                cfgs=cfg,
                interpret=True,
            )
            steps = int(np.asarray(sched.actual_steps)[0])
            self.assertLessEqual(steps, cfg.max_schedule_steps)
            expected = []
            final = {}
            for s, (p, count) in enumerate(zip(prefix, lengths)):
                origin = p % 1024 if p >= 2048 and p % 256 == 0 else 0
                for j in range(0, count, 512):
                    first = max(p + j - 2047, 0)
                    stop = p + min(count, j + 512)
                    # Enumerate intersecting KV blocks directly, independent of
                    # the production divisions for the loop's lower/upper bounds.
                    for start in range(origin, p + count, 1024):
                        if first >= start + 1024 or stop <= start:
                            continue
                        expected.append((s, j // 512, start))
                        if start + 1024 > p:
                            final[(s, start)] = j // 512
            # Check the encoded SeqAlongLaneDmaNew buffer consumed on device.
            dma_new = np.asarray(sched.dma_kv_new.data).reshape(
                -1, 1, cfg.bkv_p_new, sched.dma_kv_new.struct_size
            )
            actual = []
            writes = []
            for t in range(steps):
                s = int(sched.s_idx[t, 0])
                if s < 0:
                    continue
                j = int(sched.q_idx[t, 0])
                start = int(sched.k_idx[t, 0]) * 256
                actual.append((s, j, start))
                self.assertEqual(
                    bool(sched.do_writeback[t, 0]), final.get((s, start)) == j
                )
                reads = []
                for i in range(cfg.bkv_p_cache):
                    src, _, valid = sched.get_dma_kv_cache(t, 0, i)
                    if int(valid):
                        reads.append(int(src))
                self.assertEqual(
                    reads,
                    [
                        s * pages + x // 256
                        for x in range(start, min(start + 1024, prefix[s]), 256)
                    ],
                )
                if sched.do_writeback[t, 0]:
                    for _, _, dest, _, flags in dma_new[t, 0]:
                        if flags & 2:
                            writes.append(int(dest))
            self.assertEqual(actual, expected)
            self.assertCountEqual(
                writes,
                [
                    s * pages + x
                    for s, (p, count) in enumerate(zip(prefix, lengths))
                    for x in range(p // 256, (p + count + 255) // 256)
                ],
            )


if __name__ == "__main__":
    unittest.main()
