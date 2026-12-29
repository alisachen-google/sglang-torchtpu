"""CPU-only regression checks for launcher topology and runtime defaults."""

import unittest

from benchmark.tpu.launch_server import (
    LaunchConfig,
    load_recipe,
    plan_launch,
    resolve_server,
)


class TestRuntimeEnvironment(unittest.TestCase):
    def test_nightly_checks_final_extra_args_before_enabling_prefetch(self):
        for extra_args, enabled in (
            (["--base-gpu-id", "4"], False),
            (["--use-ray"], False),
            (["--weight-loader-disable-mmap"], False),
            (["--weight-loader-drop-cache-after-load"], True),
        ):
            with self.subTest(extra_args=extra_args):
                plan = plan_launch(
                    {
                        "server_args": {"model_path": "checkpoint", "tp_size": 8},
                        "extra_args": extra_args,
                    },
                    {"CI_WEIGHT_LOADER_PREFETCH": "1"},
                )
                self.assertEqual(
                    "--weight-loader-prefetch-checkpoints" in plan.command, enabled
                )
                if enabled:
                    self.assertNotIn(
                        "--weight-loader-drop-cache-after-load", plan.command
                    )
                    self.assertFalse(
                        plan.config.server_args["weight_loader_drop_cache_after_load"]
                    )
                else:
                    self.assertNotIn("LOCAL_SIZE", plan.env)

    def test_recipe_mmap_opt_out_keeps_the_launch_unchanged(self):
        plan = plan_launch(
            {
                "server_args": {
                    "model_path": "checkpoint",
                    "tp_size": 8,
                    "weight_loader_disable_mmap": True,
                }
            },
            {"CI_WEIGHT_LOADER_PREFETCH": "1"},
        )
        self.assertNotIn("--weight-loader-prefetch-checkpoints", plan.command)
        self.assertIn("--weight-loader-disable-mmap", plan.command)
        self.assertNotIn("LOCAL_SIZE", plan.env)

    def config(self, **runtime_envs):
        return LaunchConfig(
            {
                "model_path": "openai/gpt-oss-120b",
                "tp_size": 8,
                "enable_torch_compile": True,
            },
            runtime_envs,
        )

    def test_single_host_preserves_hardware_metadata_not_cross_host_rendezvous(self):
        inherited = {
            "TPU_TOPOLOGY": "2x2x1",
            "TPU_ACCELERATOR_TYPE": "v7x",
            "TPU_WORKER_HOSTNAMES": "prefill,decode",
            "TPU_WORKER_ID": "1",
            "TPU_PROCESS_ADDRESSES": "prefill:8470,decode:8470",
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": "prefill:8070,decode:8070",
            "TORCH_TPU_TOPOLOGY": "4,2,1,2",
            "MEGASCALE_COORDINATOR_ADDRESS": "prefill:8080",
            "TPU_VISIBLE_CHIPS": "0",
        }
        resolved, env = resolve_server(self.config(), inherited, single_host=True)
        self.assertEqual(resolved.server_args["nnodes"], 1)
        for name in ("TPU_TOPOLOGY", "TPU_ACCELERATOR_TYPE"):
            self.assertEqual(env[name], inherited[name])
        for name in inherited.keys() - {"TPU_TOPOLOGY", "TPU_ACCELERATOR_TYPE"}:
            self.assertNotIn(name, env)
        self.assertIn("TPU_WORKER_HOSTNAMES", inherited)

    def test_multihost_preserves_topology(self):
        config = self.config()
        config.server_args.update(nnodes=2, node_rank=1)
        inherited = {"TPU_TOPOLOGY": "4x2x1", "TPU_WORKER_HOSTNAMES": "host0,host1"}
        resolved, env = resolve_server(config, inherited)
        self.assertEqual(env["TPU_TOPOLOGY"], "4x2x1")
        self.assertEqual(env["TPU_WORKER_HOSTNAMES"], "host0,host1")
        self.assertEqual(resolved.server_args["dist_init_addr"], "host0:10011")

    def test_ci_prefetch_reaches_the_server_command_and_metadata(self):
        plan = plan_launch(
            {"server_args": self.config().server_args},
            inherited={"CI_WEIGHT_LOADER_PREFETCH": "1"},
        )
        self.assertIn("--weight-loader-prefetch-checkpoints", plan.command)
        self.assertEqual(plan.env["LOCAL_SIZE"], "8")
        self.assertTrue(plan.config.server_args["weight_loader_prefetch_checkpoints"])

    def test_cache_defaults_follow_resolved_model_and_home(self):
        _, env = resolve_server(
            self.config(), {"MODEL": "Qwen/Model-FP8", "HOME": "/tmp/launcher-home"}
        )
        self.assertEqual(
            env["TORCH_TPU_TIER2_COMPILATION_CACHE"], "torchtpu_qwen_model_fp8"
        )
        self.assertEqual(
            env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"],
            "/tmp/launcher-home/.cache/torch_tpu_compile_cache",
        )

    def test_cache_overrides_and_explicit_removal(self):
        tier2 = "TORCH_TPU_TIER2_COMPILATION_CACHE"
        tier3 = "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"
        _, env = resolve_server(
            self.config(**{tier2: None, tier3: "/tmp/explicit-cache"}),
            {tier2: "inherited"},
        )
        self.assertNotIn(tier2, env)
        self.assertEqual(env[tier3], "/tmp/explicit-cache")
        _, env = resolve_server(self.config(), {tier2: "retained"})
        self.assertEqual(env[tier2], "retained")
        _, env = resolve_server(self.config(), {"ENABLE_COMPILE_CACHE": "0"})
        self.assertEqual(env[tier2], "disabled")
        self.assertNotIn(tier3, env)

    def test_cache_off_disables_torch_tpu_implicit_tier2(self):
        # With no tier-2 name torch_tpu falls back to an implicit "default"
        # tier-2 cache whenever WORLD_SIZE > 1; off must say "disabled".
        sentinel = "TORCH_TPU_TIER2_COMPILATION_CACHE"
        _, env = resolve_server(self.config(), {"ENABLE_COMPILE_CACHE": "0"})
        self.assertEqual(env[sentinel], "disabled")
        _, env = resolve_server(
            self.config(), {"ENABLE_COMPILE_CACHE": "0", sentinel: "explicit"}
        )
        self.assertEqual(env[sentinel], "explicit")
        _, env = resolve_server(
            self.config(**{sentinel: None}), {"ENABLE_COMPILE_CACHE": "0"}
        )
        self.assertNotIn(sentinel, env)
        _, env = resolve_server(self.config(), {})
        self.assertNotEqual(env[sentinel], "disabled")

    def test_migrated_recipes_include_shell_runtime_defaults(self):
        for recipe in (
            "gpt_oss_120b/singlehost_spec.py",
            "qwen3_coder_30b_a3b_fp8.py",
            "qwen3_5_397b/server.py",
        ):
            with self.subTest(recipe=recipe):
                recipe_config = load_recipe("recipe/configs/" + recipe)
                _, env = resolve_server(LaunchConfig.from_dict(recipe_config), {})
                for name, expected in {
                    "TPU_ENABLE_DIAGNOSTIC_COORDINATOR": "0",
                    "TPU_DISABLE_DIAGNOSTIC_COORDINATOR": "1",
                    "TPU_DIAGNOSTIC_HARVESTER_INTERVAL_SEC": "86400",
                    "TORCH_LOGS": "+recompiles",
                    "HF_HUB_OFFLINE": "0",
                    "TRANSFORMERS_OFFLINE": "0",
                }.items():
                    self.assertEqual(env[name], expected)
                self.assertIn("TORCH_TPU_TIER2_COMPILATION_CACHE", env)
                _, overridden = resolve_server(
                    LaunchConfig.from_dict(
                        recipe_config,
                        {"HF_HUB_OFFLINE": "1", "TORCH_LOGS": None},
                    ),
                    {},
                )
                self.assertEqual(overridden["HF_HUB_OFFLINE"], "1")
                self.assertNotIn("TORCH_LOGS", overridden)

    def test_concurrency_selects_get_config(self):
        recipe = "recipe/configs/muse_spark/agentic.py"
        config = load_recipe(recipe, 24)
        self.assertEqual(config["server_args"]["max_running_requests"], 6)
        self.assertEqual(config["runtime_env"]["SGLANG_TPU_MUSE_MK_MAX_ROWS"], "48")
        for name, concurrency in (
            (recipe, 2),
            (recipe, None),
            ("recipe/configs/muse_spark/server.py", 16),
        ):
            with self.subTest(name=name, concurrency=concurrency):
                with self.assertRaises(ValueError):
                    load_recipe(name, concurrency)

    def test_agentx_pd_modes(self):
        """A PP prefill must run without the megakernel (the model rejects it under PP)."""
        from benchmark.tpu.recipe.configs.muse_spark.agentic import get_config

        prefill, decode = (get_config(24, mode=m) for m in ("prefill", "decode"))
        self.assertEqual(prefill["server_args"]["pp_size"], 2)
        for config in (prefill, decode):
            # A rank != 0 in a one-host group makes launch_server start nothing.
            self.assertEqual(config["runtime_env"]["SGLANG_LAUNCHER_RANK"], "0")
        self.assertEqual(prefill["runtime_env"]["SGLANG_TPU_MUSE_MEGAKERNEL"], "0")
        self.assertEqual(decode["runtime_env"]["SGLANG_TPU_MUSE_MEGAKERNEL"], "1")
        self.assertEqual(decode["runtime_env"]["SGLANG_RAIDEN_PIPELINE_TRANSFER"], "1")
        for config, mode in ((prefill, "prefill"), (decode, "decode")):
            self.assertEqual(config["server_args"]["disaggregation_mode"], mode)
        self.assertNotIn("disaggregation_mode", get_config(24)["server_args"])
        with self.assertRaises(ValueError):
            get_config(24, mode="router")

    def test_agentx_mk_prefill(self):
        """--mk-prefill adds its envs on the fp8 SAL pool and refuses what it cannot run."""
        from benchmark.tpu.recipe.configs.muse_spark.agentic import (
            MK_PREFILL_ENV,
            get_config,
        )

        env = get_config(24, mk_prefill=True)["runtime_env"]
        for name, value in MK_PREFILL_ENV.items():
            self.assertEqual(env[name], value)
        self.assertNotIn("SGLANG_TPU_MUSE_MK_PREFILL", get_config(24)["runtime_env"])
        for concurrency, mode in ((8, "mixed"), (24, "decode"), (24, "prefill")):
            with self.subTest(concurrency=concurrency, mode=mode):
                with self.assertRaises(ValueError):
                    get_config(concurrency, mode=mode, mk_prefill=True)

    def test_agentx_megakernel_pd_modes(self):
        """MUSE_PD_PREFILL_TP8=1: TP8 megakernel engines on both hosts over plain Raiden."""
        import os
        from unittest import mock

        from benchmark.tpu.recipe.configs.muse_spark.agentic import (
            GOLDEN_AL,
            get_config,
        )

        with mock.patch.dict(os.environ, {"MUSE_PD_PREFILL_TP8": "1"}):
            prefill, decode = (get_config(24, mode=m) for m in ("prefill", "decode"))
            # The mixed engine is untouched by the switch.
            self.assertNotIn("disaggregation_mode", get_config(24)["server_args"])
            with mock.patch.dict(os.environ, {"MUSE_PD_PREFILL": "sptp"}):
                sptp = get_config(24, mode="prefill")
            with mock.patch.dict(os.environ, {"MUSE_PD_PROFILE": "8:8:128"}):
                wide = get_config(24, mode="decode")
            with mock.patch.dict(os.environ, {"MUSE_PD_PROFILE": "8:5:64"}):
                with self.assertRaises(ValueError):
                    get_config(24, mode="decode")
        for config, mode in ((prefill, "prefill"), (decode, "decode")):
            args, env = config["server_args"], config["runtime_env"]
            self.assertEqual(args["disaggregation_mode"], mode)
            self.assertEqual(args["tp_size"], 8)
            self.assertNotIn("pp_size", args)
            self.assertEqual(env["SGLANG_TPU_MUSE_MEGAKERNEL"], "1")
            self.assertEqual(env["SGLANG_LAUNCHER_RANK"], "0")
            # No pipeline producer on either side.
            self.assertNotIn("SGLANG_RAIDEN_PIPELINE_TRANSFER", env)
            # 16 requests verifying 4 tokens: 64 rows on the tuned plan's switches.
            self.assertEqual(args["max_running_requests"], 16)
            self.assertEqual(args["speculative_num_draft_tokens"], 4)
            self.assertEqual(env["SGLANG_SIMULATE_ACC_LEN"], GOLDEN_AL[4])
            self.assertEqual(env["SGLANG_TPU_MUSE_MK_MAX_ROWS"], "64")
            self.assertEqual(env["SGLANG_TPU_MUSE_MK_OPT"], "1")
            self.assertEqual(env["SGLANG_TPU_MUSE_MK_QBLOCK"], "256")
            # The fused DFlash2 draft kernels: on the decode at 4-token verify, never on the prefill.
            for key in (
                "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL",
                "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK",
                "SGLANG_TPU_DFLASH_FUSED_KV_WRITER",
            ):
                self.assertEqual(env.get(key), "1" if mode == "decode" else None)
            self.assertEqual(config["group"], {"hosts": 1})
        # prefill/spep: whole experts per rank on the EP weight layout.
        self.assertEqual(prefill["server_args"]["ep_size"], 8)
        self.assertEqual(prefill["runtime_env"]["SGLANG_TPU_MUSE_MOE_MODE"], "ep")
        self.assertEqual(prefill["runtime_env"]["SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT"], "1")
        self.assertEqual(prefill["runtime_env"]["SGLANG_TPU_MUSE_MK_PREFILL_SP"], "1")
        self.assertEqual(prefill["server_args"]["chunked_prefill_size"], 8192)
        # prefill/sptp keeps the TP layout.
        self.assertEqual(sptp["server_args"]["ep_size"], 1)
        self.assertNotIn("SGLANG_TPU_MUSE_MOE_MODE", sptp["runtime_env"])
        self.assertEqual(sptp["runtime_env"]["SGLANG_TPU_MUSE_MK_PREFILL_SP"], "1")
        # The decode keeps its radix tree for HiCache.
        self.assertTrue(decode["server_args"]["disaggregation_decode_enable_radix_cache"])
        self.assertEqual(decode["runtime_env"]["SGLANG_TPU_MUSE_MK_EXPERT_GROUP"], "15")
        # Another profile: 8 requests verifying 8 tokens.
        self.assertEqual(wide["server_args"]["speculative_num_draft_tokens"], 8)
        self.assertEqual(wide["runtime_env"]["SGLANG_SIMULATE_ACC_LEN"], GOLDEN_AL[8])
        self.assertEqual(wide["server_args"]["tpu_compile_bs"], list(range(1, 9)))
        # 8-token verify keeps the unfused draft path until the kernels are validated there.
        self.assertNotIn("SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL", wide["runtime_env"])

    def test_agentx_pp_prefill_pd_modes(self):
        """MUSE_PD_PREFILL=pp: a PP8 prefill feeds the TP8 megakernel decode."""
        import contextlib
        import io
        import os
        from unittest import mock

        from benchmark.tpu.recipe.configs.muse_spark import agentic

        offload = "SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM"
        pp = {"MUSE_PD_PREFILL_TP8": "1", "MUSE_PD_PREFILL": "pp"}
        with mock.patch.dict(os.environ, pp):
            prefill, decode = (
                agentic.get_config(24, mode=m) for m in ("prefill", "decode")
            )
        for config in (prefill, decode):
            args, env = config["server_args"], config["runtime_env"]
            self.assertEqual(env["SGLANG_RAIDEN_PIPELINE_TRANSFER"], "1")
            self.assertEqual(env[offload], "1")
            self.assertEqual(env["SGLANG_TPU_USE_SEQ_ALONG_LANE_KV"], "1")
            self.assertEqual(args["kv_cache_dtype"], "fp8_e4m3")
            self.assertEqual(args["speculative_draft_kv_cache_dtype"], "bfloat16")
            self.assertEqual(args["page_size"], 256)
            self.assertTrue(args["enable_hierarchical_cache"])
        args, env = prefill["server_args"], prefill["runtime_env"]
        self.assertEqual((args["tp_size"], args["ep_size"], args["pp_size"]), (1, 1, 8))
        self.assertEqual(args["moe_runner_backend"], "auto")
        self.assertEqual(args["attention_backend"], "pallas_tpu_rpa_batched")
        self.assertTrue(args["disable_overlap_schedule"])
        self.assertEqual(args["chunked_prefill_size"], 8192)
        # The TP8 prefill's policy, with a window sized for a stage's small pool.
        self.assertEqual(args["hicache_write_policy"], "write_back")
        window = int(env["SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS"])
        self.assertEqual(window % args["page_size"], 0)
        self.assertGreater(window, 4 * args["chunked_prefill_size"])
        self.assertEqual(args["tpu_compile_tokens"], [1024, 2048, 4096, 8192])
        self.assertEqual(env["SGLANG_TPU_MUSE_PP_PREFILL"], "1")
        self.assertEqual(env["SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED"], "1")
        self.assertEqual(env["SGLANG_TPU_MUSE_MEGAKERNEL"], "0")
        partition = [int(n) for n in env["SGLANG_PP_LAYER_PARTITION"].split(",")]
        self.assertEqual((len(partition), sum(partition)), (8, 62))
        self.assertFalse([k for k in env if k.startswith("SGLANG_TPU_MUSE_MK_")])
        gather = [f for f in env["LIBTPU_INIT_ARGS"].split() if "offload_gather" in f]
        self.assertEqual(gather, ["--xla_tpu_offload_gather_to_sparsecore=true"])
        # The decode is the TP8 profile.
        self.assertEqual(decode["server_args"]["tp_size"], 8)
        self.assertNotIn("pp_size", decode["server_args"])
        self.assertEqual(decode["runtime_env"]["SGLANG_TPU_MUSE_MEGAKERNEL"], "1")
        self.assertEqual(decode["runtime_env"]["SGLANG_TPU_MUSE_MK_QBLOCK"], "256")
        self.assertNotIn("SGLANG_TPU_MUSE_PP_PREFILL", decode["runtime_env"])
        # The prefill's host pool and the stage store together must hold the first turns of a
        # replay (17M tokens at 84 lanes); short of that queued prompts evict each other.
        gib = 2**30
        full_token = 42.0 * gib / 10_254_080  # a stage's full KV, measured
        host = 0.7 * args["hicache_size"] * gib / full_token
        store_gb = float(decode["runtime_env"]["SGLANG_PD_OFFLOAD_STAGE_STORE_GB"])
        store = 0.67 * store_gb * gib / full_token  # the rest: windows and the draft
        self.assertGreater(host + store, 17e6)
        # The decode's own HiCache still exceeds its device pool, and both fit the host.
        own_gb = decode["server_args"]["hicache_size"]
        self.assertGreater(own_gb * gib / full_token, 6_614_784)
        self.assertLessEqual(own_gb + store_gb, 84)
        # The store has a window for every 20K tokens: the replay's sessions need one for 19K
        # (one a resume stride and one at the end; half of them are shorter than 13K tokens).
        ratio = int(decode["runtime_env"]["SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE"])
        window_tokens, page_tokens = 2048, 256
        self.assertLessEqual(ratio * window_tokens, 21_000)
        self.assertGreaterEqual(ratio * window_tokens // page_tokens, 64)
        # The fused DFlash2 draft kernels run on the decode's bf16 draft pool, as behind a
        # megakernel prefill on its fp8 one; a PP stage never drafts.
        for key in (
            "SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL",
            "SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK",
            "SGLANG_TPU_DFLASH_FUSED_KV_WRITER",
        ):
            self.assertEqual(decode["runtime_env"].get(key), "1")
            self.assertNotIn(key, prefill["runtime_env"])
        with mock.patch.dict(os.environ, {**pp, "MUSE_PD_PROFILE": "8:8:64"}):
            wide = agentic.get_config(24, mode="decode")
        # 8-token verify keeps the unfused draft path, as behind a megakernel prefill.
        self.assertNotIn("SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL", wide["runtime_env"])
        # Overrides written for the TP8 prefill fail at once, not after the model load.
        for mode, bad in (
            ("prefill", {"MUSE_PD_ARGS_JSON": '{"ep_size": 8}'}),
        ):
            with self.subTest(mode=mode, bad=bad), mock.patch.dict(os.environ, {**pp, **bad}):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(ValueError):
                        agentic.main([mode, "24", "--dry-run"])
        with mock.patch.dict(os.environ, pp), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(agentic.main(["prefill", "24", "--dry-run"]), 0)

    def _check_muse_pd_decode_dispatch(self, program, profile):
        import contextlib
        import io
        import json
        import os
        from pathlib import Path
        from unittest import mock

        from benchmark.tpu.recipe.configs.muse_spark import agentic

        overlay = json.loads(
            Path(agentic.__file__).with_name("pd_decode_dispatch.json").read_text()
        )
        self.assertEqual(
            overlay,
            {
                "SGLANG_TPU_AOT_LEAN_RUNTIME_WRAPPER": "1",
                "SGLANG_TPU_SPLIT_EXEC_DIRECT_CALL": "1",
                "SGLANG_TPU_DYNAMO_PARAMS_AS_GRAPH_ATTRS": "2",
            },
        )

        def render(extra):
            env = {
                "MUSE_PD_PREFILL_TP8": "1",
                "MUSE_PD_PREFILL": program,
                "MUSE_PD_PROFILE": profile,
                "MUSE_PD_ARGS_JSON": '{"hicache_size":6}',
                "MUSE_PD_ENV_JSON": json.dumps(
                    {"SGLANG_TPU_DFLASH_FP8_DRAFT": "0", **extra}
                ),
            }
            out = io.StringIO()
            with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
                self.assertEqual(agentic.main(["decode", "80", "--dry-run"]), 0)
            return json.loads(out.getvalue())

        reference = render({})
        self.assertFalse(overlay.keys() & reference["runtime_env"].keys())
        self.assertEqual(reference["runtime_env"]["SGLANG_TPU_DFLASH_FP8_DRAFT"], "0")
        reference["runtime_env"].update(overlay)
        self.assertEqual(render(overlay), reference)

    def test_muse_pp_high_throughput_decode_dispatch(self):
        self._check_muse_pd_decode_dispatch("pp", "14:4:64")

    def test_muse_pp_low_batch_decode_dispatch(self):
        self._check_muse_pd_decode_dispatch("pp", "1:8:64")

    def test_muse_spep_decode_dispatch(self):
        self._check_muse_pd_decode_dispatch("spep", "8:4:64")


if __name__ == "__main__":
    unittest.main()
