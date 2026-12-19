"""Regression checks for opt-in high frequency detail."""

import unittest
from unittest.mock import patch

import numpy as np
from deai_master.comparisons import detail, render
from deai_master.comparisons import detail_choice as choice


class RecommendationTests(unittest.TestCase):
    def test_decisions(self):
        for preset, hits, vocal, lead, presence, air, slope, expect in (
            (84, 300, 40, -4, -16, -29, 10, "natural-highs"),
            (84, 240, 33, -7, -18, -27, 7, "vocal-air"),
            (84, 320, 32, -4, -13, -27, 10, "off"),
            (84, 280, 12, -5, -16, -31, 10, "off"),
            (84, 300, 40, -4, -18, -48, 15, "off"),
            (73, 300, 40, -4, -16, -29, 10, "off"),
            (101, 300, 40, -4, -16, -29, 10, "off"),
        ):
            mode, why = choice.choose(preset, 120, hits, vocal, lead, presence, air, slope)
            self.assertEqual(mode, expect)
            self.assertTrue(why)

    def test_overrides_and_incompatible_presets(self):
        rec = {"mode": "natural-highs", "reason": "test"}
        for request in ("adaptive", "off", "vocal-air"):
            setting = choice.resolve(request, 84, rec)
            self.assertEqual(setting["mode"], rec["mode"] if request == "adaptive" else request)
        for key in (73, 101):
            self.assertEqual(choice.resolve("adaptive", key, rec)["mode"], "off")
            with self.assertRaises(ValueError):
                choice.resolve("vocal-air", key, rec)
        with self.assertRaises(ValueError):
            choice.resolve("invalid", 84, rec)

    def test_off_does_not_enter_processor(self):
        s = object.__new__(render.Session)
        s.x = s.three_band = np.zeros((96000, 2))
        s.pos = np.arange(len(s.x))
        s.target = -16
        s.stem = None
        with (
            patch.object(detail, "process", side_effect=AssertionError),
            patch.object(render.fidelity, "drum_body", return_value=s.x) as normal,
        ):
            y0, _ = s.render(84)
            s.detail = choice.resolve("off", 84, {})
            y1, _ = s.render(84)
            self.assertTrue(np.array_equal(y0, y1))
            self.assertEqual(normal.call_count, 2)

    def test_silence(self):
        x = np.zeros((96000, 2))
        self.assertEqual(choice.analyze(x, x, 84, 300, 65)["mode"], "off")
        self.assertFalse(detail.Detail.partials(None, x).any())


class DetailTests(unittest.TestCase):
    def test_linked_lattice_matches_continuous_recurrence(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(4907, 2))
        amount = rng.random(len(x)) * 0.89
        amount[500:2900] = 0.89
        amount[-100:] = 0.0
        actual = detail.spread(x, amount)
        reference = np.pad(x, ((0, 3), (0, 0)))
        state = np.zeros((3, 2))
        for i, v in enumerate(reference):
            k = amount[i] if i < len(x) else 0.0
            for j, d in enumerate((1 + 2 * k, 1 - k, 1 - k)):
                a = (1 - d) / (1 + d)
                b = np.sqrt(1 - a * a)
                v[:], state[j] = a * v + b * state[j], b * v - a * state[j]
        np.testing.assert_allclose(actual, reference[3:], atol=1e-13, rtol=1e-13)
        np.testing.assert_array_equal(x, detail.spread(x, np.zeros(len(x))))

    def test_articulation_guard_and_silence(self):
        fixture = object.__new__(detail.Detail)
        fixture.mode = "natural-highs"
        fixture.n = 96000
        fixture.meta = {}
        fixture.avoid = np.ones(fixture.n)
        x = np.random.default_rng(3).normal(0, 0.02, (fixture.n, 2))
        y = x.copy()
        fixture.restore(y, 1.0)
        np.testing.assert_array_equal(y, x)

    def test_stereo_safety_backoff(self):
        x = np.random.default_rng(5).normal(0, 0.02, (96000, 2))
        y = x.copy()
        y[:, 1] = y[:, 0]
        report = {}
        with patch.object(detail.common, "meter", return_value={"lufs": -16, "dbtp": -5}):
            z = detail.safe_mix(x, y, -16, report)
        self.assertEqual(report["strength"], 0)
        self.assertTrue(np.array_equal(x, z))

    def test_stop_if_base_also_clips(self):
        x = np.ones((96000, 2))
        with self.assertRaises(ValueError):
            detail.safe_mix(x, x, -16, {})
