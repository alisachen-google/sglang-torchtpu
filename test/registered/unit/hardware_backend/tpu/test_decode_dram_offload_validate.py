"""The KV offload to decode DRAM refuses what it does not support.

Every unsupported setting must stop the engine at start with a message that
names the switch and the setting, on either role, before the transfer manager
is built; a pair whose two engines disagree must fail its requests with the
reason. A setting that silently runs without the offload fails here.
"""

import functools
import inspect
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode, HiCacheDraftPlan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import startup_validation
from sglang_tpu.disaggregation.raiden import dram_offload_channel as raiden_offload
from sglang_tpu.testing.decode_dram_offload import (
    SWITCH,
    supported_engine,
    validate_engine_as,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# The recipes are a top-level package of the repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from benchmark.tpu.recipe.configs.muse_spark import agentic  # noqa: E402

# The host pools a push and a recall move.
_MOVED = (PoolName.KV, PoolName.SWA, PoolName.DRAFT, PoolName.DRAFT_SWA)

# (attribute of a supported engine, the value that breaks it, text the refusal
# must contain)
_UNSUPPORTED = (
    ("scheduler.server_args.disable_radix_cache", True, "--disable-radix-cache"),
    ("disagg.optimistic_prefill_attempts", 1, "optimistic prefill is not supported"),
    ("device.sleep_on_idle", True, "--sleep-on-idle is not supported"),
    ("scheduler.tree_cache.tree_core", object(), "Python unified radix tree"),
    ("memory.hicache_io_backend", "kernel", "--hicache-io-backend must be raiden"),
    ("memory.hicache_storage_backend", "file", "--hicache-storage-backend"),
    ("memory.enable_unified_memory", True, "--enable-unified-memory"),
    ("parallel.attn_cp_size", 2, "context parallelism"),
    ("mambaish", object(), "GDN/Mamba"),
    ("scheduler.spec_algorithm.is_none", lambda: False, "speculative decoding"),
    (
        "scheduler.model_config.is_hybrid_swa_compress",
        True,
        "compressed window state",
    ),
    ("missing_api", ["register_read(source=)"], "(missing register_read(source=))"),
    (
        "scheduler.server_args.disaggregation_transfer_backend",
        "mooncake",
        "must be raiden",
    ),
    (
        "scheduler.server_args.enable_hierarchical_cache",
        False,
        "--enable-hierarchical-cache",
    ),
    ("scheduler.server_args.dp_size", 2, "data parallelism"),
    ("scheduler.server_args.attn_dp_size", 2, "data parallelism"),
)


def _broken(path, value):
    engine = supported_engine()
    *parents, name = path.split(".")
    setattr(functools.reduce(getattr, parents, engine), name, value)
    return engine


class TestEngineRefusals(CustomTestCase):
    def test_supported_engine_starts_on_both_roles_and_both_write_policies(self):
        for role in ("prefill", "decode"):
            for policy in ("write_back", "write_through"):
                with self.subTest(role=role, policy=policy):
                    engine = supported_engine()
                    engine.memory.hicache_write_policy = policy
                    validate_engine_as(engine, role=role)

    def test_each_unsupported_setting_stops_the_engine_and_names_itself(self):
        for path, value, expected in _UNSUPPORTED:
            for role in ("prefill", "decode"):
                with self.subTest(setting=path, role=role):
                    with self.assertRaises(
                        startup_validation.UnsupportedDramOffloadConfig
                    ) as raised:
                        validate_engine_as(_broken(path, value), role=role)
                    message = str(raised.exception)
                    self.assertIn(expected, message)
                    self.assertIn(SWITCH.name, message)
                    self.assertIn(f"{role} engine", message)

    def test_decode_needs_its_radix_cache_and_the_prefill_does_not(self):
        engine = supported_engine()
        engine.disagg.disaggregation_decode_enable_radix_cache = False
        validate_engine_as(engine, role="prefill")
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig,
            "--disaggregation-decode-enable-radix-cache",
        ):
            validate_engine_as(engine, role="decode")

    def test_a_pipeline_prefill_pairs_with_a_tensor_parallel_decode(self):
        """The prefill may be a pipeline at attention TP 1; its decode opts in
        to the pipeline transfer and is not itself a pipeline."""
        engine = supported_engine()
        engine.scheduler.server_args.pp_size = 8
        validate_engine_as(engine, role="prefill")
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig,
            r"pipeline-parallel decode is not supported \(--pp-size 8\)",
        ):
            validate_engine_as(engine, role="decode")
        engine.parallel.attn_tp_size = 2
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig,
            r"pipeline-parallel prefill needs attention TP 1 .*\(--pp-size 8\)",
        ):
            validate_engine_as(engine, role="prefill")
        engine = supported_engine()
        with patch.dict("os.environ", {"SGLANG_RAIDEN_PIPELINE_TRANSFER": "1"}):
            validate_engine_as(engine, role="prefill")
            validate_engine_as(engine, role="decode")

    def test_a_draft_is_refused_in_the_pipeline_pairing_too(self):
        """The draft KV of a cached prefix is in HiCache's draft sidecar pool,
        which no pairing moves (seen live: a decode with a DFlash draft refuses
        to build its cache with the switch on)."""
        engine = supported_engine()
        engine.scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: False)
        engine.scheduler.server_args.pp_size = 8
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig, "speculative decoding"
        ):
            validate_engine_as(engine, role="prefill")
        engine.scheduler.server_args.pp_size = 1
        with patch.dict("os.environ", {"SGLANG_RAIDEN_PIPELINE_TRANSFER": "1"}):
            with self.assertRaisesRegex(
                startup_validation.UnsupportedDramOffloadConfig,
                "speculative decoding",
            ):
                validate_engine_as(engine, role="decode")

    def test_a_draft_needs_the_opt_in_and_only_the_pipeline_pairing_has_one(self):
        engine = supported_engine()
        engine.scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: False)
        with patch.dict("os.environ", {"SGLANG_PD_OFFLOAD_ALLOW_DRAFT": "1"}):
            # Between tensor-parallel engines the opt-in changes nothing.
            for role in ("prefill", "decode"):
                with self.assertRaisesRegex(
                    startup_validation.UnsupportedDramOffloadConfig,
                    r"speculative decoding is not supported \(change",
                ):
                    validate_engine_as(engine, role=role)
            engine.scheduler.server_args.pp_size = 8
            validate_engine_as(engine, role="prefill")
            engine.scheduler.server_args.pp_size = 1
            with patch.dict("os.environ", {"SGLANG_RAIDEN_PIPELINE_TRANSFER": "1"}):
                validate_engine_as(engine, role="decode")
        # Without it the refusal names the opt-in.
        engine.scheduler.server_args.pp_size = 8
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig,
            "SGLANG_PD_OFFLOAD_ALLOW_DRAFT=1 on both roles",
        ):
            validate_engine_as(engine, role="prefill")


class TestPatchActivation(CustomTestCase):
    def test_plugin_switch_controls_backend_patch_installation(self):
        from sglang_tpu import patches

        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                SWITCH.override(enabled),
                patch(
                    "sglang_tpu.disaggregation.decode_dram_offload.dram_offload_hooks.install"
                ) as install,
            ):
                patches._patch_prefill_kv_offload_to_decode_dram()
                self.assertEqual(install.call_count, int(enabled))


class TestHybridModels(CustomTestCase):
    def _hybrid(self):
        engine = supported_engine()
        engine.scheduler.model_config.is_hybrid_swa = True
        return engine

    def test_hybrid_model_is_accepted_with_its_host_tier_of_windows(self):
        engine = self._hybrid()
        engine.scheduler.tree_cache.tree_core.has_swa_host_pool = True
        validate_engine_as(engine)
        # A window cannot be cut to whole pages of one token.
        engine.scheduler.server_args.page_size = 1
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig, "--page-size > 1"
        ):
            validate_engine_as(engine)

    def test_hybrid_model_needs_the_host_tier_of_windows(self):
        engine = self._hybrid()
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig,
            "host tier of SWA windows",
        ):
            validate_engine_as(engine)


def _host_pools(*names):
    """A HiCache host pool group holding pools of these names."""
    return SimpleNamespace(entry_map={name: object() for name in names})


def _draft_worker(mode=HiCacheDraftMode.SIDECAR, layers=5):
    """The spec worker of the stage that hosts a windowed draft: its draft
    runner's pool is an SWA pool whose window sub-pool holds the draft KV."""
    pool = SimpleNamespace(swa_kv_pool=SimpleNamespace(layer_num=layers))
    return SimpleNamespace(
        hicache_draft_plan=SimpleNamespace(mode=mode, device_pools=(pool,))
    )


def _agentx_engine(role, *, stage_hosts_draft=True):
    """The engine benchmark/tpu/recipe/configs/muse_spark/agentic.py serves at
    concurrency 32, as start-up validation sees it, with its runtime
    environment. Read from the recipe: every server argument and variable
    below. Stated here, since no model is loaded: Muse Spark is a hybrid
    sliding-window model without compressed window state or recurrent state;
    the prefill has upstream's hybrid host stack (full pool, SWA pool, and the
    windowed draft's ``draft_swa`` sidecar on the stage that hosts the draft);
    the decode has pd_decode_swa_hicache's full-only host tier."""
    config = agentic.get_config(32, role)
    args = config["server_args"]
    env = {k: v for k, v in config["runtime_env"].items() if v is not None}
    engine = supported_engine()
    server_args = engine.scheduler.server_args
    server_args.disable_radix_cache = args.get("disable_radix_cache", False)
    server_args.disaggregation_transfer_backend = args[
        "disaggregation_transfer_backend"
    ]
    server_args.enable_hierarchical_cache = args["enable_hierarchical_cache"]
    server_args.pp_size = args.get("pp_size", 1)
    server_args.dp_size = args.get("dp_size", 1)
    server_args.attn_dp_size = args.get("attn_dp_size", 1)
    server_args.page_size = args["page_size"]
    engine.memory.hicache_io_backend = args["hicache_io_backend"]
    engine.memory.hicache_storage_backend = args.get("hicache_storage_backend")
    engine.memory.enable_unified_memory = args.get("enable_unified_memory", False)
    engine.memory.hicache_write_policy = args["hicache_write_policy"]
    engine.disagg.disaggregation_decode_enable_radix_cache = args.get(
        "disaggregation_decode_enable_radix_cache", False
    )
    # Optimistic prefill comes only from these two arguments.
    assert "disaggregation_decode_allocation_policy" not in args
    engine.disagg.optimistic_prefill_attempts = args.get(
        "optimistic_prefill_attempts", 0
    )
    engine.device.sleep_on_idle = args.get("sleep_on_idle", False)
    engine.parallel.attn_cp_size = args.get("attn_cp_size", 1)
    engine.parallel.attn_tp_size = args["tp_size"]
    algorithm = args.get("speculative_algorithm")
    engine.scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: algorithm is None)
    engine.scheduler.model_config.is_hybrid_swa = True
    tree_cache = engine.scheduler.tree_cache
    tree_cache.tree_core.has_swa_host_pool = role == "prefill"
    if role == "prefill":
        hosts_draft = stage_hosts_draft and algorithm is not None
        tree_cache.host_pool_group = _host_pools(
            PoolName.KV, PoolName.SWA, *([PoolName.DRAFT_SWA] if hosts_draft else [])
        )
        engine.scheduler.draft_worker = (
            _draft_worker()
            if hosts_draft
            else SimpleNamespace(hicache_draft_plan=HiCacheDraftPlan())
        )
    else:
        tree_cache.host_pool_group = _host_pools(PoolName.KV)
    return engine, env


class TestMuseSparkAgentxPair(CustomTestCase):
    """The offload starts on both engines of the Muse Spark AgentX P/D recipe:
    a PP8 TP1 prefill and a TP8 decode over the Raiden pipeline transfer, fp8
    SEQ_ALONG_LANE KV in 256-token pages, write-through HiCache on raiden,
    session radix caches, and DFLASH with a windowed draft."""

    OPT_IN = {"SGLANG_PD_OFFLOAD_ALLOW_DRAFT": "1"}

    def _validate(self, role, extra_env=None, **engine_kwargs):
        engine, env = _agentx_engine(role, **engine_kwargs)
        with patch.dict("os.environ", {**env, **(extra_env or {})}):
            validate_engine_as(engine, role=role)

    def test_the_recipe_is_the_pairing_the_tests_assume(self):
        prefill, decode = (agentic.get_config(32, role) for role in ("prefill", "decode"))
        for name, value in (
            ("pp_size", 8),
            ("tp_size", 1),
            ("kv_cache_dtype", "fp8_e4m3"),
            ("page_size", 256),
            ("speculative_algorithm", "DFLASH"),
            ("hicache_io_backend", "raiden"),
            ("hicache_mem_layout", "page_first_fused"),
            ("hicache_write_policy", "write_through"),
            ("enable_session_radix_cache", True),
            ("session_leaf_at_prompt_end", True),
        ):
            self.assertEqual(prefill["server_args"][name], value, name)
        self.assertEqual(decode["server_args"]["tp_size"], 8)
        self.assertNotIn("pp_size", decode["server_args"])
        self.assertTrue(decode["server_args"]["disaggregation_decode_enable_radix_cache"])
        self.assertEqual(decode["runtime_env"]["SGLANG_RAIDEN_PIPELINE_TRANSFER"], "1")
        for config in (prefill, decode):
            env = config["runtime_env"]
            self.assertEqual(env["SGLANG_TPU_USE_SEQ_ALONG_LANE_KV"], "1")
            self.assertEqual(env["SGLANG_TPU_RAIDEN_COALESCE_PAGES"], "1")
            # The prefill writes the draft KV; no PD hidden pool.
            self.assertEqual(env["SGLANG_TPU_PD_DECODE_DRAFT_PREFILL"], "0")
            self.assertNotIn("SGLANG_TPU_PD_PREFIX_PULL", env)

    def test_both_engines_start_with_the_draft_opt_in(self):
        self._validate("decode", self.OPT_IN)
        # The last stage hosts the draft, the stages before it do not.
        for stage_hosts_draft in (True, False):
            with self.subTest(stage_hosts_draft=stage_hosts_draft):
                self._validate("prefill", self.OPT_IN, stage_hosts_draft=stage_hosts_draft)

    def test_without_the_opt_in_each_engine_names_it(self):
        for role in ("prefill", "decode"):
            with self.subTest(role=role), self.assertRaisesRegex(
                startup_validation.UnsupportedDramOffloadConfig,
                "SGLANG_PD_OFFLOAD_ALLOW_DRAFT=1 on both roles",
            ):
                self._validate(role)

    def test_the_prefix_pull_and_the_offload_do_not_run_together(self):
        for role in ("prefill", "decode"):
            with self.subTest(role=role), self.assertRaisesRegex(
                startup_validation.UnsupportedDramOffloadConfig,
                r"P/D prefix pull is not supported .*unset SGLANG_TPU_PD_PREFIX_PULL",
            ):
                self._validate(role, {**self.OPT_IN, "SGLANG_TPU_PD_PREFIX_PULL": "1"})

    def test_the_pd_hidden_pool_is_refused(self):
        """With it the prefill writes hidden rows instead of draft KV, into a
        pool HiCache keeps no host copy of."""
        for role in ("prefill", "decode"):
            with self.subTest(role=role), self.assertRaisesRegex(
                startup_validation.UnsupportedDramOffloadConfig,
                "PD hidden pool is not supported",
            ):
                self._validate(
                    role, {**self.OPT_IN, "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL": "1"}
                )

    def test_the_decode_needs_no_host_windows_but_the_prefill_does(self):
        # Behind a pipeline prefill the decode keeps pushed windows in its
        # stage-layout pools: _agentx_engine gives it a full-only host tier.
        self._validate("decode", self.OPT_IN)
        engine, env = _agentx_engine("prefill")
        engine.scheduler.tree_cache.tree_core.has_swa_host_pool = False
        with patch.dict("os.environ", {**env, **self.OPT_IN}), self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig, "host tier of SWA windows"
        ):
            validate_engine_as(engine, role="prefill")
        # Between tensor-parallel engines the decode loads pushed windows.
        engine, env = _agentx_engine("decode")
        env.pop("SGLANG_RAIDEN_PIPELINE_TRANSFER")
        engine.scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        with patch.dict("os.environ", env), self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig, "host tier of SWA windows"
        ):
            validate_engine_as(engine, role="decode")


class TestHostPoolsThePrefillCannotMove(CustomTestCase):
    """A prefix resumes from host RAM with what HiCache loads back. The
    offload moves the full pool, the SWA pool and the two draft sidecars; a
    prefill whose host tier holds anything else is refused at start."""

    def _problems(self, pools, draft_worker=None, draft_moves=True):
        scheduler = SimpleNamespace(
            tree_cache=SimpleNamespace(host_pool_group=_host_pools(*pools)),
            draft_worker=draft_worker,
        )
        return startup_validation._host_pool_problems(scheduler, draft_moves=draft_moves)

    def test_the_four_pools_the_offload_moves_are_accepted(self):
        for pools, worker in (
            ((PoolName.KV,), None),
            ((PoolName.KV, PoolName.SWA), None),
            # A windowed draft: only the sidecar that follows the window.
            ((PoolName.KV, PoolName.SWA, PoolName.DRAFT_SWA), _draft_worker()),
            (tuple(_MOVED), _draft_worker()),
            # A stage before the last runs no draft.
            (
                (PoolName.KV, PoolName.SWA),
                SimpleNamespace(hicache_draft_plan=HiCacheDraftPlan()),
            ),
            # A draft without KV layers on this stage has no sidecar to move.
            ((PoolName.KV, PoolName.SWA), _draft_worker(layers=0)),
        ):
            with self.subTest(pools=pools):
                self.assertEqual(self._problems(pools, worker), [])

    def test_a_host_pool_of_any_other_name_is_refused(self):
        (problem,) = self._problems((PoolName.KV, PoolName.MAMBA, PoolName.INDEXER))
        self.assertIn("host pools indexer, mamba hold state", problem)
        # Without the draft opt-in the sidecars do not move either.
        (problem,) = self._problems(
            (PoolName.KV, PoolName.SWA, PoolName.DRAFT_SWA), draft_moves=False
        )
        self.assertIn("host pools draft_swa hold state", problem)

    def test_a_draft_whose_kv_has_no_sidecar_is_refused(self):
        (problem,) = self._problems((PoolName.KV, PoolName.SWA), _draft_worker())
        self.assertIn("would resume without its draft KV", problem)

    def test_a_packed_draft_needs_no_sidecar(self):
        """Its tensors are part of the target's host blocks and move with them."""
        self.assertEqual(
            self._problems((PoolName.KV,), _draft_worker(mode=HiCacheDraftMode.PACKED)),
            [],
        )

    def test_a_refusal_reaches_the_engine_start(self):
        engine, env = _agentx_engine("prefill")
        engine.scheduler.tree_cache.host_pool_group = _host_pools(
            PoolName.KV, PoolName.SWA
        )
        with patch.dict(
            "os.environ", {**env, "SGLANG_PD_OFFLOAD_ALLOW_DRAFT": "1"}
        ), self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig,
            "would resume without its draft KV",
        ):
            validate_engine_as(engine, role="prefill")


class TestNothingRunsWithTheSwitchOff(CustomTestCase):
    """With SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM unset an engine is
    the engine it was before the offload existed."""

    def setUp(self):
        self.assertFalse(SWITCH.get())

    def test_no_hook_is_installed(self):
        from sglang_tpu import patches
        from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks

        with patch.object(dram_offload_hooks, "install") as install:
            patches._patch_prefill_kv_offload_to_decode_dram()
            install.assert_not_called()
            with SWITCH.override(True):
                patches._patch_prefill_kv_offload_to_decode_dram()
            install.assert_called_once_with()

    def test_the_manager_has_no_channel_and_no_offload_handlers(self):
        from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager

        self.assertIsNone(RaidenKVManager.dram_offload_channel)
        # __init__ adds the channel and its message handlers under the switch.
        source = inspect.getsource(RaidenKVManager.__init__)
        guard = source.index("SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get()")
        self.assertLess(guard, source.index("DramOffloadChannel(self)"))
        self.assertLess(guard, source.index("dram_offload_channel.message_handlers()"))

    def test_the_hicache_transfer_manager_is_built_as_before(self):
        from sglang_tpu.raiden_transfer import RaidenKVTransfer

        calls = []
        native = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        native.KVCacheManager = lambda caches, **kwargs: calls.append(kwargs)
        buffer = SimpleNamespace(shape=(8, 4), nbytes=64)
        pool = SimpleNamespace(
            layer_num=1, start_layer=0, page_size=256, page_buffers=lambda: [buffer]
        )
        with (
            patch.dict(sys.modules, {native.__name__: native}),
            patch(
                "sglang_tpu.raiden_transfer.host_control_port_candidates",
                side_effect=AssertionError("no control port without the offload"),
            ),
        ):
            RaidenKVTransfer(pool, num_host_pages=8)
        self.assertEqual(
            calls,
            [
                dict(
                    local_control_port=0,
                    host_blocks_to_allocate=8,
                    unsafe_skip_buffer_lock=True,
                )
            ],
        )

    def test_the_decode_swa_component_is_wrapped_only_for_host_windows(self):
        from sglang_tpu import pd_decode_swa_hicache

        window_host = {
            "finalize_match_result_in_tree_core",
            "build_hicache_transfers",
            "_collect_unbacked_swa_nodes",
        }

        def wrapped():
            return {name for _, name, _ in pd_decode_swa_hicache._patch_targets()}

        base = wrapped()
        self.assertFalse(base & window_host)
        with SWITCH.override(True):
            self.assertEqual(wrapped(), base | window_host)
            # Behind a pipeline prefill the decode keeps its own host tier.
            with patch.dict("os.environ", {"SGLANG_RAIDEN_PIPELINE_TRANSFER": "1"}):
                self.assertEqual(wrapped(), base)
                self.assertFalse(pd_decode_swa_hicache.keeps_swa_windows_in_host())

    def test_a_pipeline_request_carries_no_offload_field(self):
        """The decode's pipeline request and the stage that receives it ask
        the channel only when the manager has one."""
        from sglang_tpu.disaggregation.raiden import pipeline

        for function in (
            pipeline.PipelineTransfer.register_decode,
            pipeline.PipelineTransfer._on_producer_message,
        ):
            source = inspect.getsource(function)
            self.assertEqual(source.count("dram_offload_channel"), 1)
            self.assertIn(
                'offload = getattr(mgr, "dram_offload_channel", None)\n'
                "        if offload is not None:",
                source,
            )


class TestTpuSyncHostApi(CustomTestCase):
    def _installed(self, manager):
        module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        module.KVCacheManager = manager
        torch_pkg = ModuleType("tpu_sync.api.torch")
        torch_pkg.kv_cache_manager = module
        return patch.dict(
            sys.modules,
            {
                "tpu_sync": ModuleType("tpu_sync"),
                "tpu_sync.api": ModuleType("tpu_sync.api"),
                "tpu_sync.api.torch": torch_pkg,
                module.__name__: module,
            },
        )

    def test_probe_names_exactly_the_host_parameters_a_build_lacks(self):
        class Current:
            def register_read(self, req_id, uuid, blocks, source="device"): ...

            def start_read(
                self, req_id, uuid, address, remote, local, destination="device"
            ): ...

        class Older:
            def register_read(self, req_id, uuid, blocks): ...

            def start_read(self, req_id, uuid, address, remote, local): ...

        missing = [
            "register_read(source=)",
            "start_read(destination=)",
        ]
        for manager, expected in ((Current, []), (Older, missing)):
            with self.subTest(manager.__name__), self._installed(manager):
                self.assertEqual(
                    startup_validation._missing_tpu_sync_host_api(), expected
                )


# ---- Lower-priority cases: less common paths, wire round trips, wording ----


class TestEngineRefusalsExtra(CustomTestCase):
    def test_every_problem_is_reported_at_once(self):
        engine = supported_engine()
        engine.memory.enable_unified_memory = True
        engine.scheduler.server_args.pp_size = 2
        with self.assertRaises(
            startup_validation.UnsupportedDramOffloadConfig
        ) as raised:
            validate_engine_as(engine, role="decode")
        self.assertIn("--enable-unified-memory", str(raised.exception))
        self.assertIn("pipeline-parallel decode", str(raised.exception))


class TestPairRefusals(CustomTestCase):
    def test_switch_must_match_on_both_roles(self):
        for mine, theirs in ((True, False), (False, True)):
            with self.subTest(mine=mine, theirs=theirs), SWITCH.override(mine):
                reason = raiden_offload.peer_switch_mismatch(decode_enabled=theirs)
                self.assertIn("same value on both roles", reason)
                self.assertIn(
                    "on for " + ("this engine" if mine else "its decode"), reason
                )
        for value in (True, False):
            with SWITCH.override(value):
                self.assertIsNone(
                    raiden_offload.peer_switch_mismatch(decode_enabled=value)
                )

    def test_resharding_is_refused_only_with_the_switch_on(self):
        with SWITCH.override(True):
            self.assertIn(
                "resharding", raiden_offload.resharding_refusal(decode_enabled=False)
            )
        with SWITCH.override(False):
            self.assertIsNone(raiden_offload.resharding_refusal(decode_enabled=False))
            # A decode with the switch on would otherwise run without the
            # offload and never say so.
            self.assertIn(
                "same value on both roles",
                raiden_offload.resharding_refusal(decode_enabled=True),
            )


if __name__ == "__main__":
    unittest.main()
