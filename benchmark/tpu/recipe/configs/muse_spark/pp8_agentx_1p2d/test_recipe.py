"""Run the launch contract tests locally, without a server or an accelerator."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class RecipeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.env = {
            "PATH": temp.name + os.pathsep + os.defpath,
            "MODEL_PATH": "/model with spaces",
            "DRAFT_PATH": "/draft",
            "SGLANG_HOST_IP": "192.0.2.1",
            "PREFILL_URL": "http://192.0.2.1:30001",
            "DECODE_A_URL": "http://192.0.2.2:30002",
            "DECODE_B_URL": "http://192.0.2.3:30002",
        }
        for name in ("sglang", "python3"):
            command = Path(temp.name, name)
            command.write_text(
                "#!/bin/sh\n"
                f"exec {shlex.quote(sys.executable)} -c '"
                "import json, os, sys\n"
                'print(json.dumps([sys.argv[1:], dict(os.environ)]))\' "$@"\n'
            )
            command.chmod(0o700)

    def launch(self, *args, **env):
        return subprocess.run(
            ["bash", ROOT / "run.sh", *args],
            env={**self.env, **env},
            cwd="/",
            capture_output=True,
            text=True,
        )

    def command(self, *args):
        result = self.launch(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_pp_prefill_can_retain_all_draft_weights(self):
        key = "SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS"
        args, env = self.command("serve", "prefill")
        result = self.launch("serve", "prefill", **{key: "0"})
        self.assertEqual(result.returncode, 0, result.stderr)
        control_args, control_env = json.loads(result.stdout)
        self.assertEqual(control_args, args)
        self.assertEqual(control_env, {**env, key: "0"})

    def test_production_and_replay(self):
        for role, group in (("prefill", "--pp-size"), ("decode", "--tp-size")):
            with self.subTest(role=role):
                args, env = self.command("serve", role)
                replay_args, replay = self.command("agentx", role)
                self.assertEqual(args, replay_args)
                for settings in (env, replay):
                    self.assertNotIn(
                        "xla_tpu_dvfs_p_state", settings["LIBTPU_INIT_ARGS"]
                    )
                self.assertEqual(args[0], "serve")
                self.assertEqual(args[args.index("--disaggregation-mode") + 1], role)
                self.assertEqual(
                    args[args.index("--model-path") + 1], self.env["MODEL_PATH"]
                )
                self.assertEqual(args[args.index(group) + 1], "8")
                self.assertEqual(
                    args[args.index("--speculative-num-draft-tokens") + 1], "8"
                )
                self.assertNotIn("--speculative-draft-kv-cache-dtype", args)
                self.assertEqual(env["SGLANG_TPU_DFLASH_FP8_DRAFT"], "0")
                self.assertEqual(env["SGLANG_TPU_DFLASH2_MEGAKERNEL"], "0")
                self.assertFalse(any(k.startswith("SGLANG_SIMULATE_") for k in env))
                self.assertEqual(replay["SGLANG_SIMULATE_ACC_LEN"], "4.05")
                self.assertEqual(replay["SGLANG_SIMULATE_ACC_METHOD"], "match-expected")
                self.assertEqual(
                    replay["SGLANG_SIMULATE_ACC_TOKEN_MODE"], "real-draft-token"
                )
                self.assertEqual(
                    {k: v for k, v in env.items() if k.startswith("SGLANG_")},
                    {
                        k: v
                        for k, v in replay.items()
                        if k.startswith("SGLANG_")
                        and not k.startswith("SGLANG_SIMULATE_")
                    },
                )

    def test_prefetched_shards_remain_available_to_later_ranks(self):
        for options in ((), ("--spep-control",)):
            for role in ("prefill", "decode"):
                for mode in ("serve", "agentx"):
                    with self.subTest(options=options, role=role, mode=mode):
                        args, _ = self.command(*options, mode, role)
                        self.assertIn("--weight-loader-prefetch-checkpoints", args)
                        self.assertNotIn("--weight-loader-drop-cache-after-load", args)
                        self.assertNotIn("--weight-loader-disable-mmap", args)

    def _check_buffered(self, *command):
        *options, mode, role = command
        expected, env = self.command(*command)
        self.assertEqual(
            [expected, env],
            self.command(*options, "--checkpoint-io", "mmap", mode, role),
        )
        args, new_env = self.command(
            *options, "--checkpoint-io", "buffered", mode, role
        )
        index = expected.index("--weight-loader-prefetch-checkpoints")
        expected[index : index + 1] = [
            "--weight-loader-disable-mmap",
            "--model-loader-extra-config",
            '{"enable_multithread_load":false}',
        ]
        self.assertEqual(args, expected)
        self.assertEqual(env, new_env)

    def test_buffered_pp_prefill(self):
        self._check_buffered("serve", "prefill")

    def test_buffered_decode_replay(self):
        self._check_buffered("--tuned", "agentx", "decode")

    def test_buffered_spep_control(self):
        self._check_buffered("--tuned", "--spep-control", "serve", "prefill")

    def test_mmap_only_skips_prefetch_with_one_reader_per_rank(self):
        for options in ((), ("--spep-control",)):
            for role in ("prefill", "decode"):
                for mode in ("serve", "agentx"):
                    with self.subTest(options=options, role=role, mode=mode):
                        args, env = self.command(
                            *options, "--checkpoint-io", "buffered", mode, role
                        )
                        args.remove("--weight-loader-disable-mmap")
                        self.assertEqual(
                            self.command(
                                *options, "--checkpoint-io", "mmap-only", mode, role
                            ),
                            [args, env],
                        )
                        self.assertNotIn("--weight-loader-prefetch-checkpoints", args)
                        self.assertNotIn("--weight-loader-drop-cache-after-load", args)
                        index = args.index("--model-loader-extra-config")
                        self.assertEqual(
                            json.loads(args[index + 1]),
                            {"enable_multithread_load": False},
                        )

    def test_reject_unknown_checkpoint_io(self):
        self.assertEqual(
            self.launch("--checkpoint-io", "other", "serve", "decode").returncode, 2
        )

    def test_reject_checkpoint_io_for_router(self):
        self.assertEqual(
            self.launch("--checkpoint-io", "buffered", "serve", "router").returncode, 2
        )

    def test_worker_bind_addresses(self):
        for role in ("prefill", "decode"):
            for ip, bind in (("192.0.2.1", "0.0.0.0"), ("2001:db8::1", "::")):
                with self.subTest(role=role, ip=ip):
                    self.env["SGLANG_HOST_IP"] = ip
                    args, env = self.command("serve", role)
                    self.assertEqual(args[args.index("--host") + 1], bind)
                    self.assertEqual(env["SGLANG_HOST_IP"], ip)
        result = self.launch("serve", "decode", SGLANG_HOST_IP="[2001:db8::1]")
        self.assertEqual(result.returncode, 2)
        self.assertIn("SGLANG_HOST_IP", result.stderr)

    def test_ipv6_loopback_and_worker_origins(self):
        self.env.update(
            PREFILL_URL="http://[2001:db8::1]:30001",
            DECODE_A_URL="http://[2001:db8::2]:30002",
            DECODE_B_URL="http://[2001:db8::3]:30002",
        )
        args, _ = self.command("serve", "router")
        self.assertEqual(args[args.index("--host") + 1], "::1")
        for name in ("PREFILL_URL", "DECODE_A_URL", "DECODE_B_URL"):
            self.assertIn(self.env[name], args)

    def test_gateway_container_example(self):
        args, env = self.command("serve", "router")
        readme = (ROOT / "README.md").read_text()
        block = readme.split("```bash\ndocker run ", 1)[1].split("```", 1)[0]
        cmd = shlex.split(block.replace("\\\n", ""))
        self.assertEqual(cmd[:3], ["--rm", "--network", "host"])
        index = cmd.index("$ROUTER_IMAGE")
        self.assertEqual(cmd[3:index:2], ["-e"] * ((index - 3) // 2))
        self.assertEqual(
            dict(v.split("=", 1) for v in cmd[4:index:2]),
            {
                k: v
                for k, v in env.items()
                if k.startswith("SGLANG_") and k not in self.env
            },
        )
        self.assertEqual(
            [self.env[v[1:]] if v.startswith("$") else v for v in cmd[index + 1 :]],
            args[2:],
        )

    def test_spep_control(self):
        for options in ((), ("--tuned",)):
            control = (*options, "--spep-control")
            self.assertEqual(
                self.command(*options, "serve", "router"),
                self.command(*control, "serve", "router"),
            )
            for mode in ("serve", "agentx"):
                with self.subTest(options=options, mode=mode):
                    args, env = self.command(*options, mode, "decode")
                    other_args, other = self.command(*control, mode, "decode")
                    self.assertEqual(args, other_args)
                    self.assertEqual(
                        env.pop("SGLANG_PP_LAYER_PARTITION"), "7,8,8,8,8,8,8,7"
                    )
                    for key, pp, sp in (
                        ("SGLANG_RAIDEN_PIPELINE_TRANSFER", "1", "0"),
                        ("SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE", "8", "1"),
                    ):
                        self.assertEqual(env.pop(key), pp)
                        self.assertEqual(other.pop(key), sp)
                    self.assertEqual(env, other)
                    prune = "SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS"
                    self.assertNotIn(prune, env)
                    args, env = self.command(*options, mode, "prefill")
                    other_args, other = self.command(*control, mode, "prefill")
                    for flag, value in (
                        ("--pp-async-batch-depth", "5"),
                        ("--pp-max-micro-batch-size", "16"),
                    ):
                        i = args.index(flag)
                        self.assertEqual(args.pop(i + 1), value)
                        args.pop(i)
                    for flag, pp, sp in (
                        ("--tp-size", "1", "8"),
                        ("--ep-size", "1", "8"),
                        ("--pp-size", "8", "1"),
                        ("--moe-runner-backend", "auto", "pallas_tpu_fused_rs"),
                    ):
                        i = args.index(flag) + 1
                        self.assertEqual(args[i], pp)
                        args[i] = sp
                    self.assertEqual(args, other_args)
                    self.assertEqual(env["SGLANG_TPU_MUSE_PP_PREFILL"], "1")
                    self.assertEqual(env.pop(prune), "1")
                    self.assertNotIn(prune, other)
                    for key in (
                        "SGLANG_PP_LAYER_PARTITION",
                        "SGLANG_TPU_MUSE_PP_PREFILL",
                        "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF",
                    ):
                        self.assertNotIn(key, other)
                    for key in (
                        "MEGAKERNEL",
                        "MK_PREFILL",
                        "MK_PREFILL_SP",
                        "MK_SP_EP_LAYOUT",
                    ):
                        self.assertEqual(other["SGLANG_TPU_MUSE_" + key], "1")
                    self.assertEqual(other["SGLANG_TPU_MUSE_MOE_MODE"], "ep")
                    self.assertEqual(other["SGLANG_TPU_MUSE_MK_QBLOCK"], "256")
                    for key, value in env.items():
                        if not key.startswith(
                            (
                                "SGLANG_PP_",
                                "SGLANG_TPU_PP_",
                                "SGLANG_TPU_MUSE_PP_",
                                "SGLANG_RAIDEN_PIPELINE_",
                                "SGLANG_TPU_ENABLE_PP_",
                            )
                        ):
                            self.assertEqual(other[key], value, key)

    def test_router(self):
        args, env = self.command("serve", "router")
        self.assertEqual(args[:2], ["-m", "sglang_router.launch_router"])
        self.assertEqual(args.count("--decode"), 2)
        self.assertEqual(args[args.index("--prefill") + 2], "8998")
        self.assertNotIn("--mini-lb-wait-for-prefill", args)
        self.assertEqual(env["SGLANG_MINI_LB_DECODE_LOAD_METRIC"], "decode_resident_kv")
        self.assertNotIn("SGLANG_SIMULATE_ACC_LEN", env)

    def test_tuned_requires_both_upstream_features(self):
        for mode in ("serve", "agentx"):
            for role in ("prefill", "decode"):
                with self.subTest(role=role, mode=mode):
                    base, _ = self.command(mode, role)
                    tuned, _ = self.command("--tuned", mode, role)
                    index = base.index("--schedule-policy") + 1
                    self.assertEqual(base[index], "fcfs")
                    base[index] = "lpf"
                    self.assertEqual(tuned, base)
        args, _ = self.command("--tuned", "serve", "router")
        self.assertIn("--mini-lb-wait-for-prefill", args)
        self.assertEqual(args[args.index("--queue-size") + 1], "100")
        self.assertEqual(args[args.index("--queue-timeout-secs") + 1], "1200")

    def test_reject_overrides(self):
        for name in (
            "SGLANG_TORCHTPU_SRC",
            "SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT",
            "SGLANG_RAIDEN_PIPELINE_TRANSFER",
            "SGLANG_PP_LAYER_PARTITION",
            "SGLANG_SIMULATE_ACC_LEN",
            "SGLANG_TPU_SPEC_SIMULATE_ACC_LEN_BY_STEPS",
            "SGLANG_TPU_DFLASH_FP8_DRAFT",
            "SGLANG_TPU_DFLASH2_MEGAKERNEL",
            "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
            "SGLANG_MINI_LB_DECODE_PREALLOC_BACKLOG",
        ):
            with self.subTest(name=name):
                result = self.launch("serve", "decode", **{name: "1"})
                self.assertEqual(result.returncode, 2)
                self.assertIn(name, result.stderr)
                self.assertFalse(result.stdout)

    def test_reject_invalid_routes(self):
        self.assertEqual(self.launch("agentx", "router").returncode, 2)
        for key, value in (
            ("DECODE_B_URL", self.env["DECODE_A_URL"]),
            ("PREFILL_URL", "http://192.0.2.1:30001/"),
            ("DECODE_B_URL", "http://192.0.2.3:30001"),
            ("SGLANG_MINI_LB_DECODE_MAX_WAITING", "1"),
        ):
            with self.subTest(key=key):
                result = self.launch("serve", "router", **{key: value})
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
