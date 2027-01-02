"""Exercise the shell interface without a server, TPU, credentials or corpus."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Test fixture for the command builder only. A live replay must never be invoked.
BUILDER = """
build_replay_cmd() {
    echo "$PREFILL_TP/$PREFILL_PP_SIZE/$PREFILL_EP $DECODE_NUM_WORKERS/$DECODE_TP $DURATION $AIPERF_WARMUP_REQUESTS_PER_LANE"
    echo "$TRACE_SOURCE_FLAG $AIPERF_REQUIRED_SERVER_METRIC_PREFIX $KV_OFFLOADING $KV_OFFLOAD_BACKEND"
    REPLAY_CMD="profile --server-metrics ${AIPERF_SERVER_METRICS_URLS//,/ } --output-artifact-dir $1/aiperf_artifacts"
}
run_agentic_replay_and_write_outputs() { exit 99; }
"""


class TestPairedClient(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.lib = self.root / "benchmarks" / "benchmark_lib.sh"
        self.lib.parent.mkdir()
        self.lib.write_text(BUILDER)
        self.work = self.root / "stage"
        self.work.mkdir()
        (self.work / "prepared").touch()
        self.env = {
            "PATH": os.defpath,
            "INFMAX_CONTAINER_WORKSPACE": temp.name,
            "AIPERF_VENV": str(self.root / "venv"),
            "CLIENT_DIR": str(self.work),
            "ROUTER_URL": "http://[::1]:30000",
            "PREFILL_URL": "http://[::1]:30001",
            "DECODE_A_URL": "http://[::2]:30002",
            "DECODE_B_URL": "http://[::3]:30002",
            "CONC": "16",
        }

    def launch(self, *args, **env):
        return subprocess.run(
            ["bash", HERE / "run.sh", *args],
            env={**self.env, **env},
            text=True,
            check=False,
            capture_output=True,
            cwd=self.root,
        )

    def test_layout_and_metrics(self):
        for layout, shape in [("pp8", "1/8/1"), ("spep", "8/1/8")]:
            with self.subTest(layout=layout):
                p = self.launch(layout, "--print-command")
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertIn(shape + " 2/8 3600 10", p.stdout)
                self.assertIn(
                    "--public-dataset semianalysis_cc_traces_weka_062126 sglang: dram hicache",
                    p.stdout,
                )
                expected = " ".join(
                    self.env[key] + "/metrics"
                    for key in ("PREFILL_URL", "DECODE_A_URL", "DECODE_B_URL")
                )
                self.assertIn("--server-metrics " + expected + " ", p.stdout)
                self.assertFalse((self.work / "results").exists())

    def test_lane_warmups(self):
        p = self.launch("pp8", "--print-command", AIPERF_WARMUP_REQUESTS_PER_LANE="1")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("3600 1\n", p.stdout)

    def test_reject_unsupported_settings(self):
        for override in (
            {"CONC": "0"},
            {"AIPERF_WARMUP_REQUESTS_PER_LANE": "0"},
            {"DECODE_B_URL": self.env["DECODE_A_URL"]},
            {"PREFILL_URL": "http://[::1]:30002"},
            {"DECODE_A_URL": "http://host:30002/metrics"},
            {"MAX_MODEL_LEN": "1024"},
            {"AIPERF_UNSAFE_OVERRIDE": "true"},
            {"AIPERF_EXPERIMENTAL_FAST": "1"},
            {"AIPERF_EXTRA_INPUTS": "{}"},
        ):
            with self.subTest(override=override):
                self.assertEqual(
                    self.launch("pp8", "--print-command", **override).returncode, 2
                )

    def test_missing_metrics_flag(self):
        self.lib.write_text(BUILDER.replace("--server-metrics", "--missing"))
        self.assertEqual(self.launch("spep", "--print-command").returncode, 2)

    def test_missing_runtime(self):
        self.assertEqual(self.launch("pp8").returncode, 2)

    def test_export_requires_each_worker_during_profiling(self):
        # Exercise the post-run checks with a local metrics fixture.
        venv = self.root / "venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "python").symlink_to(sys.executable)
        (venv / "aiperf").symlink_to(sys.executable)
        self.lib.write_text(
            BUILDER.replace(
                "exit 99;",
                """
            AIPERF_PYTHON="$AIPERF_VENV/bin/python"
            mkdir "$1/aiperf_artifacts"
            cp "$CLIENT_DIR/export.json" "$1/aiperf_artifacts/server_metrics_export.json"
        """,
            )
        )
        for i, (phase, n, expected) in enumerate(
            [("profiling", 3, 0), ("profiling", 2, 1), ("warmup", 3, 1)]
        ):
            workers = ("PREFILL_URL", "DECODE_A_URL", "DECODE_B_URL")[:n]
            series = [
                {"endpoint_url": self.env[worker] + "/metrics"} for worker in workers
            ]
            report = {
                "metrics_phase": phase,
                "metrics": {"sglang:num_running_reqs": {"series": series}},
            }
            (self.work / "export.json").write_text(json.dumps(report))
            p = self.launch("pp8", CONC=str(i + 1))
            self.assertEqual(p.returncode, expected, p.stderr)

    def test_preparation_rejects_wrong_corpus(self):
        target = self.root / "new"
        env = {
            **self.env,
            "CLIENT_DIR": str(target),
            "TOKENIZER_DIR": str(self.root),
            "TRACES_FILE": str(self.root / "traces.jsonl"),
        }
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
            "chat_template.jinja",
            "traces.jsonl",
            "not_needed.py",
        ):
            (self.root / name).write_text("test")
        command = ["bash", HERE / "prepare.sh"]
        p = subprocess.run(
            command, env=env, text=True, check=False, capture_output=True, cwd=self.root
        )
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("FAILED", p.stdout)
        self.assertFalse((target / "prepared").exists())
        self.assertFalse(list(target.rglob("*.py")))
        self.assertEqual(
            self.launch("pp8", "--print-command", CLIENT_DIR=str(target)).returncode, 2
        )
        again = subprocess.run(
            command, env=env, check=False, capture_output=True, cwd=self.root
        )
        self.assertNotEqual(again.returncode, 0)
