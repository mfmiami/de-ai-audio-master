"""Peak protection for aligned stem renders, including non-block-length WAVs."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from deai_master.comparisons import common, headroom, render


@unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
class HeadroomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.source, cls.stems = root / "mix.wav", root / "stems"
        cls.stems.mkdir()
        x = np.random.default_rng(7).uniform(-.1, .1, (2 * common.SR + 137, 2))
        x[[0, -1]] = 0
        x[common.SR] = [.98, -.7]
        sf.write(cls.source, x, common.SR, subtype="PCM_24")
        for name in ("Drums.wav", "Lead Vocal.wav"):
            sf.write(cls.stems / name, x / 2, common.SR, subtype="PCM_24")

    def setUp(self):
        self.session = render.Session(self.source, self.stems, 120.)

    def test_safe_print_is_untouched(self):
        y = self.session.x * .5
        stats = headroom.measure(y)
        out, final = headroom.finish(y, stats, target=stats["lufs"])
        self.assertIs(out, y)
        self.assertIs(final, stats)
        self.assertNotIn("headroom", final)

    def test_final_peak_only_uses_one_gain_and_keeps_endpoints(self):
        s = self.session
        with patch.object(s, "render", return_value=(s.x, s.pos)) as call:
            y, pos, stats = s.checked_render(84)
        call.assert_called_once_with(84)
        self.assertIs(pos, s.pos)
        report = stats["headroom"]
        self.assertEqual(report["working_gain_db"], 0.)
        self.assertLess(report["gain_db"], 0.)
        self.assertLessEqual(stats["peak8"], -1.1)
        self.assertLessEqual(stats["dbtp"], -1.)
        self.assertEqual(stats["clips"], 0)
        self.assertLessEqual(abs(stats["lufs"] - report["target_lufs"]), .05)
        np.testing.assert_array_equal(y[[0, -1]], 0.)
        np.testing.assert_allclose(y, headroom.matched_reference(s.x, stats), atol=2**-22)
        np.testing.assert_array_equal(s.x, sf.read(self.source)[0])

    def test_retry_links_mix_and_stems_and_isolates_cached_audio(self):
        s = self.session
        s.dry = object()
        drums = s.stem("drums")
        calls = []

        def render_loud(work, k):
            calls.append(k)
            if work is s:
                raise common.HeadroomError("studio peak")
            self.assertNotIn("dry", vars(work))
            gain = work.stem.gain
            self.assertLess(gain, 1.)
            np.testing.assert_array_equal(work.x, s.x * gain)
            np.testing.assert_array_equal(work.stem("drums"), drums * gain)
            np.testing.assert_array_equal(work.stem["Drums.wav"], drums * gain)
            if "three_band" not in vars(work):
                work.three_band = work.x.copy()
                work._edge_ms[73] = [3, 6]
            return work.three_band, work.pos

        with patch.object(render.Session, "render", render_loud):
            y, _, stats = s.checked_render(84)
            b, _, _ = s.checked_render(73)
        self.assertEqual(calls, [84, 84, 73])
        self.assertEqual(s.stem.gain, 1.)
        self.assertEqual(s._edge_ms[73], [3, 6])
        self.assertNotIn("three_band", vars(s))
        self.assertLessEqual(stats["headroom"]["working_gain_db"], -3.)
        self.assertLess(stats["headroom"]["gain_db"], 0.)
        np.testing.assert_array_equal(y, b)
        np.testing.assert_array_equal(s.stem("drums"), drums)
        np.testing.assert_array_equal(s.x, sf.read(self.source)[0])

    def test_retry_stops_after_one_failure(self):
        with patch.object(render.Session, "render", side_effect=common.HeadroomError()) as call:
            with self.assertRaisesRegex(ValueError, "safe mix"):
                self.session.checked_render(101)
        self.assertEqual(call.call_count, 2)

    def test_invalid_audio_and_unrelated_errors_are_never_retried(self):
        s = self.session
        for problem in (ValueError("alignment"), (s.x[:-1], s.pos),
                        (s.x * np.nan, s.pos), (2 * s.x, s.pos), (.5 * s.x, s.pos)):
            with patch.object(render.Session, "render", side_effect=[problem]) as call:
                with self.assertRaises(ValueError):
                    s.checked_render(84)
            self.assertEqual(call.call_count, 1)
