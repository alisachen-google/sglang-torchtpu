"""CPU regressions for planning a TPU decode KV pool."""

import contextlib
import io
import json
import os
import unittest
from fractions import Fraction
from unittest.mock import patch

from benchmark.tpu import plan_decode_window
from benchmark.tpu.recipe.configs.muse_spark import agentic


class DecodeWindowTest(unittest.TestCase):
    def plan(self, **overrides):
        args = dict(
            full_tokens=6614784,
            window_tokens=411648,
            full_bytes=4096,
            window_bytes=14336,
            page_size=256,
            min_window_tokens=2 * 59136,
            ratios=[Fraction(1, d) for d in (80, 32, 64, 48)],
        )
        return plan_decode_window.plan(**(args | overrides))

    def test_capacity_and_alignment(self):
        result = self.plan()
        self.assertEqual(result["budget_bytes"], 32995540992)
        self.assertEqual(result["decode_overlay"], {"swa_full_tokens_ratio": 1 / 64})
        self.assertEqual(
            [
                (row["full_tokens"], row["window_tokens"], row["eligible"])
                for row in result["estimates"]
            ],
            [
                (7261184, 225280, True),
                (7507968, 155648, True),
                (7637760, 118784, True),
                (7717888, 96256, False),
            ],
        )
        for row in result["estimates"]:
            self.assertLessEqual(
                row["full_tokens"] * 4096 + row["window_tokens"] * 14336,
                result["budget_bytes"],
            )

    def test_floor_applies_after_alignment(self):
        self.assertEqual(
            self.plan(min_window_tokens=118784)["decode_overlay"],
            {"swa_full_tokens_ratio": 1 / 64},
        )
        self.assertEqual(
            self.plan(min_window_tokens=118785)["decode_overlay"],
            {"swa_full_tokens_ratio": 1 / 48},
        )
        self.assertIsNone(self.plan(min_window_tokens=300000)["decode_overlay"])

    def test_alternate_geometry_and_no_gain(self):
        result = self.plan(
            full_tokens=1024,
            window_tokens=1024,
            full_bytes=1,
            window_bytes=2,
            page_size=16,
            min_window_tokens=384,
            ratios=[Fraction(1), Fraction(1, 4), Fraction(1, 4), Fraction(1, 8)],
        )
        self.assertEqual(len(result["estimates"]), 3)
        self.assertEqual(result["decode_overlay"], {"swa_full_tokens_ratio": 0.25})
        self.assertFalse(result["estimates"][0]["eligible"])
        self.assertIsNone(self.plan(ratios=[Fraction(1, 16)])["decode_overlay"])

    def test_bad_inputs(self):
        for change in (
            dict(page_size=0),
            dict(full_bytes=-1),
            dict(window_bytes=0),
            dict(min_window_tokens=0),
            dict(window_tokens=411904),
            dict(full_tokens=6614785),
            dict(ratios=[]),
            dict(ratios=[Fraction(0)]),
            dict(ratios=[Fraction(5, 4)]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.plan(**change)

    def test_json_cli(self):
        f = io.StringIO()
        with contextlib.redirect_stdout(f):
            plan_decode_window.main(
                "--full-tokens 1024 --window-tokens 1024 --full-bytes 1 --window-bytes 2 --page-size 16 --min-window-tokens 384 1/4 0.125".split()
            )
        self.assertEqual(
            json.loads(f.getvalue())["decode_overlay"], {"swa_full_tokens_ratio": 0.25}
        )

    def test_only_ratio_changes_in_both_decode_recipes(self):
        overlay = self.plan()["decode_overlay"]
        for mode in ("pp", "spep"):
            env = {
                "MUSE_PD_PREFILL_TP8": "1",
                "MUSE_PD_PREFILL": mode,
                "MUSE_PD_PROFILE": "4:8:64",
            }

            def render(extra):
                f = io.StringIO()
                args = {"disaggregation_decode_extra_slots": 16, **extra}
                with (
                    patch.dict(
                        os.environ,
                        {**env, "MUSE_PD_ARGS_JSON": json.dumps(args)},
                        clear=True,
                    ),
                    contextlib.redirect_stdout(f),
                ):
                    agentic.main(["decode", "80", "--dry-run"])
                return json.loads(f.getvalue())

            with self.subTest(mode=mode):
                before, after = render({}), render(overlay)
                self.assertEqual(
                    before["server_args"].pop("swa_full_tokens_ratio"), 1 / 16
                )
                self.assertEqual(
                    after["server_args"].pop("swa_full_tokens_ratio"), 1 / 64
                )
                self.assertEqual(before, after)
