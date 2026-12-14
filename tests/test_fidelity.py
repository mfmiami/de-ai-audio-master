"""Local comparison finishes. No real recordings or network access required."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from experiments.v290 import fidelity, metrics
from experiments.v290.common import SR, positions
from experiments.v290.render import Session, VERSIONS
from test_regression import make_synthetic_fixture


class FidelityTests(unittest.TestCase):
    def test_direct_uses_aligned_source_before_room(self):
        x = np.column_stack([np.linspace(-.1, .1, SR), np.linspace(.1, -.1, SR)])
        dry = x[::-1].copy()
        pos = positions(len(x))
        source = x.copy()
        with (patch.object(fidelity.contour, "warp", return_value=source) as warp,
              patch.object(fidelity, "match") as align):
            y = fidelity.direct(x, dry, pos, -16.)
        warp.assert_called_once_with(x, pos)
        align.assert_called_once_with(source, -16.)
        np.testing.assert_allclose(y, .88 * source + .12 * dry, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(x, source)
        np.testing.assert_array_equal(x[::-1], dry)

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg for EBU R128 metering")
    def test_direct_exports_keep_room_and_standard_mix_intact(self):
        self.assertTrue({49, 57, 58}.issubset(VERSIONS))
        x, tracks, rate = make_synthetic_fixture("vocal-dance")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stems = root / "stems"
            stems.mkdir()
            for name, audio in tracks.items():
                sf.write(stems / name, audio, rate, subtype="PCM_24")
            source = root / "source.wav"
            sf.write(source, x, rate, subtype="PCM_24")
            s = Session(source, stems, 128)
            dry, room, pos = s.dry.copy(), s.room.copy(), s.pos.copy()
            with patch.object(fidelity, "direct", wraps=fidelity.direct) as prepare:
                baseline = s.direct.copy()
                for k in (58, 49, 57, 59, 69, 70):
                    s.export(k, root)
                    path = root / f"{k}.wav"
                    result = json.loads(path.with_suffix(".json").read_text())
                    self.assertEqual(result["version"], k)
                    self.assertEqual(result["wet_ratio"], .16)
                    self.assertEqual(result["varispeed_pct"], 0)
                    self.assertEqual(result["frames"], len(x))
                    self.assertEqual(result["direct_processed_share"], .12)
                    if k in (69, 70):
                        self.assertEqual(result["edge_fade_ms"], [12, 24])
                        child = sf.read(path)[0]
                        parent = sf.read(root / ("59.wav" if k == 69 else "57.wav"))[0]
                        np.testing.assert_array_equal(child[[0, -1]], 0.)
                        np.testing.assert_array_equal(child[576:-1152], parent[576:-1152])
                    else:
                        self.assertNotIn("edge_fade_ms", result)
                    self.assertEqual(result["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                    self.assertEqual(result["metrics"]["clips"], 0)
                    self.assertLessEqual(abs(result["metrics"]["lufs"] - s.target), .05)
                    self.assertEqual(sf.info(path).subtype, "PCM_24")
                    if k != 49:
                        self.assertFalse(np.array_equal(sf.read(path)[0], baseline))
                    np.testing.assert_array_equal(s.direct, baseline)
                    np.testing.assert_array_equal(s.pos, pos)
                    np.testing.assert_array_equal(s.dry, dry)
                    np.testing.assert_array_equal(s.room, room)
                self.assertEqual(prepare.call_count, 1)

    def test_three_band_preserves_source_and_has_no_crossover_delay(self):
        rng = np.random.default_rng(300)
        x = rng.normal(0., .075, (SR, 2))
        np.testing.assert_array_equal(fidelity._three_band(x, x), x)
        impulse = np.zeros_like(x)
        impulse[SR // 2, 1] = .25
        result = fidelity._three_band(np.zeros_like(x), impulse)
        np.testing.assert_array_equal(result[:, 0], 0.)
        self.assertEqual(np.argmax(abs(result[:, 1])), SR // 2)
        np.testing.assert_allclose(result[1:], result[:0:-1], atol=1e-15)
        y = fidelity._three_band(x, impulse)
        np.testing.assert_allclose(y[:, ::-1], fidelity._three_band(x[:, ::-1], impulse[:, ::-1]),
                                   atol=1e-13)

    def test_three_band_passband_gains(self):
        time = np.arange(SR) / SR
        x = np.zeros((SR, 2))
        for hz, share in [(100, .34), (2400, .055), (12000, .165)]:
            carrier = np.sin(2 * np.pi * hz * time)
            dry = np.column_stack([carrier, -.4 * carrier])
            delta = fidelity._three_band(x, dry)
            np.testing.assert_allclose(delta[512:-512], dry[512:-512] * share, atol=1e-5)

    def test_unknown_blend_and_presence_modes_are_rejected(self):
        x = np.zeros((SR, 2))
        with patch.object(fidelity, "match"):
            with self.assertRaisesRegex(ValueError, "blend"):
                fidelity.direct(x, x, np.arange(len(x)), -16., blend="typo")
        with self.assertRaisesRegex(ValueError, "presence"):
            fidelity.presence(99, x, x, None, np.arange(len(x)), -16.)

    def test_no_activity_is_safe(self):
        silent = np.zeros((2 * SR, 2))
        pos = positions(len(silent))
        y = silent.copy()
        fidelity._restore_attacks(silent, y, pos, silent, silent)
        fidelity._short_peaks(silent, y, silent, pos)
        fidelity._bass(silent, y, pos)
        np.testing.assert_array_equal(y, silent)
        for i in range(8):
            powers = np.zeros((250, 2))
            m, s = fidelity._gains(powers, powers, i)
            np.testing.assert_array_equal(m, 0.)
            np.testing.assert_array_equal(s, 0.)

    def test_project_midpoints_and_clamp_ends(self):
        a = np.arange(12, dtype=float)
        pos = np.arange(len(a) * 240, dtype=float)
        np.testing.assert_array_equal(fidelity._project(a, pos), a)
        b = np.stack([a, a * 2.], axis=1)
        np.testing.assert_array_equal(fidelity._project(b, pos + 240), b[np.r_[1:12, 11]])
        np.testing.assert_array_equal(fidelity._project(b, pos - 240), b[np.r_[0, 0:11]])

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg for EBU R128 metering")
    def test_three_band_and_adaptive_exports(self):
        x, tracks, sr = make_synthetic_fixture("vocal-dance", dur_s=6.)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stems = root / "stems"
            stems.mkdir()
            for name, audio in tracks.items():
                sf.write(stems / name, audio, sr, subtype="PCM_24")
            source = root / "source.wav"
            sf.write(source, x, sr, subtype="PCM_24")
            s = Session(source, stems, 128)
            saved = s.three_band.copy()
            for k, share in [(84, None), (73, None), (74, .065), (75, .12)]:
                self.assertIn(k, VERSIONS)
                s.export(k, root)
                d = json.loads((root / f"{k}.json").read_text())
                self.assertEqual(d["edge_fade_ms"], [12, 24])
                if k == 84:
                    self.assertEqual(d["drum_band_hz"], 705)
                    self.assertEqual(d["drum_gain_limit_db"], .92)
                if k in (73, 84):
                    np.testing.assert_array_equal(s.three_band, saved)
                    self.assertEqual(d["direct_crossovers_hz"], [760, 6850])
                    self.assertEqual(d["direct_processed_shares"], [.34, .055, .165])
                    self.assertNotIn("direct_processed_share", d)
                else:
                    self.assertEqual(d["direct_processed_share"], share)
                self.assertEqual(d["wet_ratio"], .16)
                self.assertEqual(d["frames"], len(x))
                y, rate = sf.read(root / f"{k}.wav")
                self.assertEqual(rate, sr)
                np.testing.assert_array_equal(y[[0, -1]], 0.)
                self.assertEqual(d["metrics"]["clips"], 0)
                self.assertIn("rms25_p90", d["metrics"])
                self.assertIn("crest25_p90", d["metrics"])
            self.assertNotEqual((root / "73.wav").read_bytes(), (root / "84.wav").read_bytes())
            self.assertNotEqual((root / "74.wav").read_bytes(), (root / "75.wav").read_bytes())

    def test_edge_edit_preserves_pcm_between_short_fades(self):
        base = np.full((SR, 2), .125)
        y = fidelity.fade_edges(base)
        np.testing.assert_array_equal(y[[0, -1]], 0.)
        np.testing.assert_array_equal(y[576:-1152], base[576:-1152])
        np.testing.assert_array_equal(base, .125)
        np.testing.assert_array_equal(y, fidelity.fade_edges(base))
        self.assertLess(y[280, 0], .065)
        self.assertGreater(y[290, 0], .060)
        with self.assertRaisesRegex(ValueError, "overlap"):
            fidelity.fade_edges(base[:1727])

        with self.assertRaisesRegex(ValueError, "two samples"):
            fidelity.fade_edges(base, fade_ms=(1, 0))

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg for EBU R128 metering")
    def test_loud_opening_shortens_fades_and_preserves_the_interior(self):
        x, tracks, rate = make_synthetic_fixture("hiphop", dur_s=2.02, seed=172)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stems = root / "stems"
            stems.mkdir()
            for name, audio in tracks.items():
                sf.write(stems / name, audio, rate, subtype="PCM_24")
            source = root / "source.wav"
            sf.write(source, x, rate, subtype="PCM_24")
            s = Session(source, stems, 92)
            with patch.object(fidelity, "fade_edges", wraps=fidelity.fade_edges) as edit:
                for k in (84, 73):
                    s.export(k, root)
                    data = json.loads((root / f"{k}.json").read_text())
                    self.assertEqual(data["edge_fade_ms"], [6, 12])
                    self.assertLessEqual(abs(data["metrics"]["lufs"] - s.target), .05)
                    audio, _ = sf.read(root / f"{k}.wav")
                    np.testing.assert_array_equal(audio[[0, -1]], 0.)
                self.assertEqual(edit.call_count, 2)
                base = edit.call_args_list[0].args[0]
                np.testing.assert_array_equal(audio[288:-576], base[288:-576])

    def test_no_fade_pair_can_bypass_the_loudness_check(self):
        s = Session.__new__(Session)
        s.target, s._edge_ms = -16., {}
        with (patch("experiments.v290.render.meter", return_value={"lufs": -16.051}),
              self.assertRaisesRegex(ValueError, "loudness check")):
            s._fade(73, np.full((SR, 2), .125))
        self.assertFalse(s._edge_ms)

    def test_weak_bands_and_width_corrections_are_bounded(self):
        a = np.tile([.25, .001], (500, 1))
        for i, (_, _, cut, boost, width, _) in enumerate(fidelity._BANDS):
            m, s = fidelity._gains(a, a[:, ::-1] * 1.e-6, i)
            self.assertTrue(np.isfinite(m).all() and np.isfinite(s).all())
            self.assertLessEqual(np.max(m), boost + .95 + 1.e-9)
            self.assertLessEqual(np.max(abs(s - m)), width + 1.e-9)
            m, s = fidelity._gains(np.zeros_like(a), a, i)
            self.assertGreaterEqual(np.min(m), -cut - 1.e-9)
            self.assertLessEqual(np.max(s), 0.)

    def test_bass_moves_toward_reference_and_stays_mono(self):
        tone = .12 * np.sin(2 * np.pi * np.arange(SR * 3) * 57 / SR)
        x = np.column_stack([tone, tone])
        y = .85 * x
        before = abs(y - x).mean()
        fidelity._bass(x, y, np.arange(len(x)))
        self.assertLess(abs(y - x).mean(), before)
        np.testing.assert_array_equal(y[:, 0], y[:, 1])

    def test_bands_are_stereo_symmetric_and_leave_input_intact(self):
        z = np.random.default_rng(372).normal(0., .065, (2 * SR, 2))
        x = z * np.array([.72, .81])
        before = z.copy()
        pos = positions(len(x))
        left = fidelity._restore_bands(x, z, pos)
        right = fidelity._restore_bands(x[:, ::-1], z[:, ::-1], pos)
        np.testing.assert_array_equal(z, before)
        np.testing.assert_allclose(left[:, ::-1], right, atol=1e-10)
        self.assertLess(abs(left - x).mean(), abs(z - x).mean())

    def test_drum_body_gain_is_linked_and_bounded_at_overlapping_hits(self):
        positions = np.array([SR // 4, SR // 4 + 2160, SR // 2])
        tone = np.sin(2 * np.pi * np.arange(SR) * 80. / SR)
        base = .1 * np.column_stack([tone, -.7 * tone])
        base[positions + 45, 0] = .42
        reference = 1.5 * base
        reference[SR // 2:] = .65 * base[SR // 2:]
        e = fidelity._drum_body_gain(reference, base, base, positions, positions)
        self.assertLessEqual(abs(e).max(), .92)
        self.assertAlmostEqual(e.max(), .92, delta=.01)
        self.assertAlmostEqual(e.min(), -.92, delta=.01)
        self.assertLess(np.max(abs(e[positions + 45])), .18)
        np.testing.assert_array_equal(e[:SR // 4 - 500], 0.)
        np.testing.assert_array_equal(e[SR // 2 + 2400:], 0.)
        swapped = fidelity._drum_body_gain(reference[:, ::-1], base[:, ::-1],
                                            base[:, ::-1], positions, positions)
        np.testing.assert_allclose(e, swapped, atol=1.e-12)
        for low in (np.zeros_like(base), -base):
            np.testing.assert_array_equal(
                fidelity._drum_body_gain(reference, base, low, positions, positions), 0.)
        np.testing.assert_array_equal(
            fidelity._drum_body_gain(base, base, base, positions, positions), 0.)

    def test_drum_body_silent_stem_and_boundaries(self):
        base = np.random.default_rng(52).normal(0., .05, (SR * 2, 2))
        result = fidelity.drum_body(base, base, lambda _: np.zeros_like(base),
                                    np.arange(len(base)), -16.)
        np.testing.assert_array_equal(result, base)
        self.assertFalse(np.shares_memory(result, base))
        src = np.array([5000, 8100])
        dst = np.array([0, len(base)])
        np.testing.assert_array_equal(
            fidelity._drum_body_gain(base, base * .7, base, src, dst), 0.)

    def test_attack_shape_detects_lost_body_under_equal_peaks(self):
        x = np.zeros((SR, 2))
        i = SR // 3
        w = SR // 40
        x[i:i + w] = .25
        x[i, 0] = .5
        # Move just the master and its alignment map. The window includes a
        # single unchanged peak, followed by a 6 dB drop in the body.
        y = np.roll(x, 96, axis=0)
        y[i + 97:i + 96 + w] *= .5
        pos = np.arange(SR) - 96
        result = metrics._attack_shape(x, y, np.array([0, i, SR // 2, SR - 3]), pos)
        self.assertEqual(result["active_hits_25ms"], 1)
        self.assertAlmostEqual(result["rms25_p90"], 6., delta=.04)
        self.assertAlmostEqual(result["crest25_p90"], result["rms25_p90"])
        y[i + 96:i + 96 + w] = .5 * x[i:i + w]
        result = metrics._attack_shape(x, y, np.array([i]), pos)
        self.assertAlmostEqual(result["crest25_p90"], 0.)
        self.assertAlmostEqual(result["rms25_p90"], 20 * np.log10(2))

    def test_attack_shape_returns_null_for_empty_or_inaudible_windows(self):
        x = np.zeros((SR, 2))
        for events in (np.array([], dtype=int), np.array([SR // 2])):
            stats = metrics._attack_shape(x, x, events, np.arange(len(x)))
            self.assertEqual(stats, dict(active_hits_25ms=0, rms25_p90=None,
                                         crest25_p90=None))

    def test_peak_window_uses_louder_channel_and_excludes_tail(self):
        z = np.zeros((SR, 2))
        z[4000 - 96, 0] = -.26
        z[4000 + 359, 1] = .44
        z[4000 + 960, 1] = -.70
        peaks, centers = fidelity._crests(z, [4000])
        self.assertEqual(peaks[0], .44)
        self.assertEqual(centers[0], 4359)

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg for EBU R128 metering")
    def test_print_order_and_reproduction(self):
        self.assertTrue({42, 44}.issubset(VERSIONS))
        x, tracks, rate = make_synthetic_fixture("vocal-dance")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stems = root / "stems"
            stems.mkdir()
            for name, audio in tracks.items():
                sf.write(stems / name, audio, rate, subtype="PCM_24")
            source = root / "mix.wav"
            sf.write(source, x, rate, subtype="PCM_24")
            s = Session(source, stems, 128)
            ref = s.x.copy()
            with patch.object(fidelity, "matched", wraps=fidelity.matched) as matched:
                s.export(44, root)
                first = s.matched.copy()
                s.export(42, root)
                y, pos = s.render(44)
                self.assertEqual(matched.call_count, 1)
                np.testing.assert_array_equal(y, sf.read(root / "44.wav")[0])
                np.testing.assert_array_equal(s.matched, first)
                np.testing.assert_array_equal(s.x, ref)
                np.testing.assert_array_equal(pos, s.pos)
            for k in (42, 44):
                path = root / f"{k}.wav"
                info = sf.info(path)
                self.assertEqual((info.frames, info.samplerate, info.channels, info.subtype),
                                 (len(x), SR, 2, "PCM_24"))
                meta = json.loads(path.with_suffix(".json").read_text())
                self.assertEqual(meta["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(meta["wet_ratio"], .16)
                self.assertEqual(meta["varispeed_pct"], 0)
                self.assertLessEqual(max(meta["metrics"][v] for v in ["peak8", "dbtp"]), -1.)
                self.assertLessEqual(abs(meta["metrics"]["lufs"] - s.target), .05)
                self.assertEqual(meta["metrics"]["clips"], 0)
                with self.assertRaises(FileExistsError):
                    s.export(k, root)


if __name__ == "__main__":
    unittest.main()
