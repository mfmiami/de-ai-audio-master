"""Synthetic 48 kHz fixtures for quality.measure. No files or browser needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from deai_master.comparisons import dsp, metrics, render
from deai_master.comparisons.quality import analyze, measure


SR = 48_000
HIT = SR // 40


def tone(hz, n=SR):
    return .1 * np.sin(2 * np.pi * hz * np.arange(n) / SR)


def stereo(mid, side=0.):
    return np.column_stack((mid + side, mid - side))


def change(db):
    return 10 ** (db / 20.)


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.pos = np.arange(SR, dtype=float)
        self.x = stereo(tone(440) + tone(6000), .3 * tone(800))

    def run_check(self, y, drums=(), vocals=(), **kwargs):
        out = measure(self.x, y, self.pos, drums, vocals, **kwargs)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        kinds = [h["kind"] for h in out["highlights"]]
        self.assertEqual(len(set(kinds)), len(kinds))
        return out["metrics"], {h["kind"]: h for h in out["highlights"]}

    def test_identity_including_partial_tail_and_read_only_input(self):
        self.x = self.x.astype("f")
        self.x.flags.writeable = False
        metrics, cues = self.run_check(self.x, [0, SR - HIT], [0, 100], stop=SR - 1)
        self.assertEqual(cues, {})
        self.assertEqual(metrics["drums"]["count"], 1)
        self.assertEqual(metrics["vocals"]["count"], 2)
        for row in metrics.values():
            self.assertEqual(row["db"], 0.)

    def test_silence_and_inactive_bands(self):
        silent = np.zeros_like(self.x)
        for x, y in [(self.x, silent), (silent, self.x), (silent, silent)]:
            self.x = x
            metrics, cues = self.run_check(y, [2000], [1100])
            self.assertFalse(cues)
            for value in metrics.values():
                self.assertEqual(value, dict(db=None, count=0))
        self.x = stereo(tone(440) + 1e-5 * tone(6000), 1.e-6 * tone(500))
        metrics, cues = self.run_check(stereo(tone(440), .2 * tone(850)), [], [5500])
        self.assertFalse(cues)
        for value in metrics.values():
            self.assertEqual(value, dict(db=None, count=0))

    def test_signed_event_cues_absolute_percentile_and_crop(self):
        at = np.array([500, 4000, 8000, 15000, 22000, 23000])
        y = self.x.copy()
        for i, gain in zip(at, (8., -1., .2, 3., -6., 0.)):
            y[i:i+HIT] *= change(gain)
        # Include the first three complete inside events. End at exactly 25 ms.
        metrics, cues = self.run_check(y, at, at[1:3], start=2000, stop=15000+HIT)
        self.assertEqual(metrics["drums"], dict(db=2.6, count=3))
        self.assertEqual(metrics["vocals"], dict(db=.92, count=2))
        self.assertEqual(cues["drums"], dict(kind="drums", db=3., time=13000/SR))
        self.assertEqual(cues["vocals"], dict(kind="vocals", db=-1., time=2000/SR))

    def test_low_band_movement_does_not_change_vocal_brightness(self):
        self.x = stereo(tone(440) + .3 * tone(6000))
        target = stereo(2. * tone(440) + .3 * tone(6000))
        metrics, cues = self.run_check(target, [], [4800, 12000])
        self.assertEqual(metrics["vocals"], dict(db=0., count=2))
        self.assertNotIn("vocals", cues)
        self.assertEqual(cues["tone"]["db"], -6.0206)
        self.assertEqual(metrics["width"], dict(db=None, count=0))

    def test_width_only_and_gain_invariance(self):
        # Equal-power frequencies on each side of the tone split.
        mid = tone(440) + tone(6000)
        side = .5 * (tone(800) + tone(8000))
        self.x = stereo(mid, side)
        y = stereo(mid, side * change(-2.))
        y[:SR//2] = self.x[:SR//2]
        metrics, cues = self.run_check(y * 1.4)
        self.assertEqual(metrics["tone"], dict(db=0., count=2))
        self.assertEqual(metrics["width"], dict(db=1.8, count=2))
        self.assertEqual(cues, dict(width=dict(kind="width", db=-2., time=.75)))

    def test_alignment_and_crop_on_both_clocks(self):
        lag = 271
        self.pos = np.clip(self.pos - lag, 0, SR - 1)
        y = np.roll(self.x, lag, axis=0)
        at = np.array([200, 19600, 30000, 42000])
        y[at[1] + lag:at[1] + lag + HIT] *= .5
        # First event is outside the source range, last one straddles the output end.
        metrics, cues = self.run_check(y, at, at, start=300, stop=42000 + HIT)
        for key in ("drums", "vocals"):
            self.assertEqual(metrics[key]["count"], 2)
            self.assertEqual(cues[key]["db"], -6.0206)
            self.assertAlmostEqual(cues[key]["time"], (at[1] + lag - 300) / SR)

    def test_small_changes_are_measured_but_only_larger_ones_marked(self):
        metrics, cues = self.run_check(self.x * change(.03), [9000], [9000])
        self.assertFalse(cues)
        self.assertEqual(metrics["drums"]["db"], .03)
        metrics, cues = self.run_check(self.x * change(.06), [9000], [9000])
        self.assertEqual(set(cues), {"drums", "vocals"})
        self.assertEqual(metrics["width"]["db"], 0.)

    def test_multiple_batches_and_no_mutation(self):
        # Deliberately cover >32 overlapping events and >32 spectral frames.
        self.x = np.tile(self.x, (3, 1))
        before = self.x.copy()
        self.pos = np.arange(len(self.x), dtype=float)
        y = self.x * .8
        events = np.arange(0, len(y) - HIT + 1, HIT)
        metrics, cues = self.run_check(y, events, events)
        self.assertEqual(metrics["drums"], dict(db=1.9382, count=len(events)))
        self.assertEqual(metrics["vocals"], dict(db=1.9382, count=len(events)))
        self.assertEqual(metrics["width"]["count"], 6)
        self.assertEqual(set(cues), {"drums", "vocals"})
        np.testing.assert_array_equal(self.x, before)
        np.testing.assert_array_equal(y, before * .8)

    def test_empty_ranges_and_invalid_shapes(self):
        for stop in (0, 1, HIT-1):
            metrics, cues = self.run_check(self.x, [0], [0], stop=stop)
            self.assertFalse(cues)
            self.assertTrue(all(row["db"] is None for row in metrics.values()))
        for bad in [(-1, 2), (5, 4), (0, SR+1)]:
            with self.assertRaises(ValueError):
                self.run_check(self.x, start=bad[0], stop=bad[1])
        with self.assertRaises(ValueError):
            self.run_check(self.x[:, 0])
        with self.assertRaises(ValueError):
            self.run_check(self.x, [[14]])

    def test_analyze_uses_stems_as_timestamps_only(self):
        stems = {"drums": stereo(tone(110)), "lead": stereo(tone(4500))}
        drums = np.array([3000, 27000])
        vocals = np.array([7000, 33000])
        y = .75 * self.x
        with (patch.object(dsp, "_stem_attacks", return_value=(drums, None)) as hits,
              patch.object(metrics, "_lead_events", return_value=vocals) as entries):
            result = analyze(self.x, y, stems.__getitem__, self.pos, SR // 2, SR)
        hits.assert_called_once_with(stems["drums"], SR)
        entries.assert_called_once_with(stems["lead"])
        self.assertEqual(result, measure(self.x, y, self.pos, drums, vocals, SR // 2, SR))
        self.assertEqual(result["metrics"]["vocals"]["count"], 1)
        self.assertEqual(result["highlights"][0]["time"], (27000 - SR // 2) / SR)

    def test_export_reports_quality_for_supported_finishes_without_reprinting(self):
        session = render.Session.__new__(render.Session)
        session.x = self.x
        session.stem = Mock(return_value=self.x)
        session._edge_ms = {73: [12, 24]}
        session.target = -16.
        session.bpm = 120.
        y = .75 * self.x
        y.flags.writeable = False
        reference = analyze(self.x, y, session.stem, self.pos)
        raw = []
        with tempfile.TemporaryDirectory() as directory, patch.object(
            metrics, "measure", return_value={"tone": .1}
        ):
            for version in (49, 73, 84, 101):
                with self.subTest(version=version):
                    session.stem.reset_mock()
                    session.checked_render = Mock(return_value=(y, self.pos, {"clips": 0}))
                    stats = session.export(version, directory)
                    self.assertEqual(session.stem.call_count, 2)
                    wav, report = render.output_paths(Path(directory), version)
                    raw.append(wav.read_bytes())
                    self.assertEqual(json.loads(report.read_text())["metrics"], stats)
                    self.assertEqual(stats["tone"], .1)
                    if version == 49:
                        self.assertNotIn("quality", stats)
                    else:
                        self.assertEqual(stats["quality"], reference)
        self.assertEqual(len(set(raw)), 1)


if __name__ == "__main__":
    unittest.main()
