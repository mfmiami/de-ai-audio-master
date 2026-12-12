"""Vocal Dance room presets, using only deterministic synthetic audio."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

TESTS_DIR = Path(__file__).resolve().parent
for path in (TESTS_DIR, TESTS_DIR.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from test_regression import make_synthetic_fixture, verify_wav_header_44_bytes
from deai_master.cli import engine


PRESETS = ("reference", "balanced", "refined")
FEATURES = ("individual_stems", "transient_protection", "section_tonal_matching", "source_aware_treble")


class RoomAcousticsTests(unittest.TestCase):
    sr = 48000

    def test_reflections_reduce_early_energy_by_one_db_preserving_total(self):
        ir = np.zeros((self.sr // 10, 2))
        # These impulses arrive 39 and 70 ms after a 15 ms predelay.
        early, late = 54 * 48, 85 * 48
        ir[early], ir[late] = [0.8, -0.6], [-0.4, 0.3]
        shaped = engine._room_reflections(ir, self.sr, predelay_ms=15)
        np.testing.assert_allclose(shaped[early], ir[early] * 10 ** (-1 / 20), atol=1e-12)
        self.assertGreater(np.linalg.norm(shaped[late]), np.linalg.norm(ir[late]))
        self.assertAlmostEqual(np.sum(shaped ** 2), np.sum(ir ** 2), places=10)

    def test_room_mix_sets_16_percent_rms_before_bus_eq(self):
        rng = np.random.default_rng(42)
        dry = rng.normal(0, .1, (12000, 2))
        wet = rng.normal(0, .002, dry.shape)
        with patch.object(engine, "_room_eq"):
            mixed = engine._room_mix(dry, wet, dry, self.sr, np.arange(len(dry)), None)
        self.assertAlmostEqual(np.linalg.norm(mixed - dry) / np.linalg.norm(dry), .16, places=12)

    def test_room_analysis_matches_perceived_level_before_estimating_corrections(self):
        # Two signals with equal RMS but different frequency content have different loudness.
        t = np.arange(self.sr * 2) / self.sr
        x = np.repeat((.05 * np.sin(2 * np.pi * 500 * t))[:, None], 2, axis=1)
        y = np.repeat((.05 * np.sin(2 * np.pi * 4000 * t))[:, None], 2, axis=1)
        self.assertAlmostEqual(np.linalg.norm(x), np.linalg.norm(y), places=9)

        def loudness(audio):
            return engine._integrated_lufs(engine._bs1770_k_weight(audio, self.sr), self.sr)

        target = loudness(x)
        self.assertGreater(loudness(y) - target, 2)
        engine._room_match(y, self.sr, target)
        self.assertAlmostEqual(loudness(y), target, places=6)

    def test_side_eq_changes_only_side(self):
        t = np.arange(4800) / self.sr
        mid, side = np.sin(2 * np.pi * 500 * t), np.cos(2 * np.pi * 1500 * t)
        y = np.column_stack((mid + side, mid - side))
        engine._room_eq(y, self.sr, (1000, 2000), 513, -.2, "side")
        np.testing.assert_allclose(y.mean(axis=1), mid, atol=1e-12)
        # The FIR has unity gain at the band center, away from its edges.
        actual_side = .5 * (y[:, 0] - y[:, 1])
        np.testing.assert_allclose(actual_side[256:-256], .8 * side[256:-256], atol=1e-12)

    def test_partial_section_keeps_the_same_smooth_gain_ramp(self):
        sr = 44100
        n = 6 * sr + sr // 8
        for seconds in (1, 3):
            with self.subTest(seconds=seconds):
                db = np.array([-.5, .5])
                full = engine._room_gain(db, 8 * sr, sr, seconds)
                partial = engine._room_gain(db, n, sr, seconds)
                np.testing.assert_allclose(partial, full[:n], atol=1e-12)
                curve = 20 * np.log10(1 + full)
                np.testing.assert_allclose(curve[[0, -1]], db, atol=1e-12)
                self.assertGreaterEqual(np.diff(curve).min(), -1e-12)
                self.assertLess(np.diff(curve).max(), 2 / (seconds * sr))

    def test_room_rejects_silence_or_bass_only(self):
        positions = np.arange(self.sr // 2, dtype=float)
        bass = np.sin(2 * np.pi * 60 * positions / self.sr)
        bass = np.column_stack((bass, bass))
        for ref, message in ((np.zeros_like(bass), "audible input"), (bass, "non-bass stem")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                engine._apply_room_preset(ref.copy(), ref, self.sr, positions,
                                          {"3 Bass.wav": ref}, "refined")


class RoomPresetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "mix.wav"
        self.stems = self.source.parent / "mix Stems"
        self.out = self.source.parent / "out"

    def fixture(self, sr=48000, seconds=2.25):
        mix, stems, _ = make_synthetic_fixture("vocal-dance", sr=sr, dur_s=seconds)
        sf.write(self.source, mix, sr, subtype="PCM_24")
        self.stems.mkdir()
        for name, samples in stems.items():
            sf.write(self.stems / name, samples, sr, subtype="PCM_24")
        return len(mix)

    def render(self, **overrides):
        options = dict(stems_dir=str(self.stems), mode="full", profile="auto",
                       bpm=120, oversample=4, force_python_lufs=True)
        with redirect_stdout(io.StringIO()):
            return engine.process_track(str(self.source), str(self.out), **{**options, **overrides})

    def check_render(self, result, preset, sr, frames):
        self.assertEqual(result["profile"], "vocal-dance")
        self.assertEqual(result["room_preset"], preset)
        self.assertAlmostEqual(result["room_rms_ratio"], 0.16 if preset != "off" else 0.0)
        self.assertEqual(result["varispeed_pct"], 0)
        for feature in FEATURES:
            self.assertTrue(result[feature], feature)
        self.assertEqual(sum(row["active"] for row in result["stem_details"]), 6)
        path = Path(result["output_wav"])
        verify_wav_header_44_bytes(path)
        info = sf.info(path)
        self.assertEqual((info.samplerate, info.frames, info.channels, info.subtype),
                         (sr, frames, 2, "PCM_24"))
        return path

    def test_full_presets_distinct_from_each_other_and_manual_zero_room(self):
        frames = self.fixture()
        paths, renders = set(), set()
        for preset in ("off", *PRESETS):
            with self.subTest(preset=preset):
                # The same processing flags without a room must not share an output name.
                options = (dict.fromkeys(FEATURES, True) | {"varispeed_pct": 0}
                           if preset == "off" else {"room_preset": preset})
                result = self.render(**options)
                path = self.check_render(result, preset, 48000, frames)
                self.assertFalse(result["any_nan_or_inf"])
                self.assertLessEqual(result["proc_tp_dbtp"], -1.0)
                paths.add(path)
                renders.add(path.read_bytes())
        self.assertEqual(len(paths), 4)
        self.assertEqual(len(renders), 4)

    def test_audition_crossing_section_boundary_at_44100(self):
        sr = 44100
        self.fixture(sr, seconds=6.75)
        result = self.render(room_preset="refined", mode="audition", varispeed_pct=0,
                             audition_ranges="4.5-6.75")
        # Two 2.25-second excerpts separated by one second of silence.
        self.check_render(result, "refined", sr, int(5.5 * sr))
        pair, = result["pairs"]
        self.assertEqual(pair["source_range_s"], [4.5, 6.75])
        self.assertEqual(pair["proc_at_s"], [3.25, 5.5])
        self.assertLessEqual(pair["proc_tp"], -1.0)

    def test_rejects_incompatible_settings_and_misaligned_stems(self):
        self.fixture()
        for options in ({"varispeed_pct": 0.5}, {"varispeed_pct": -1}, {"profile": "rock"},
                        {"stems_dir": None, "profile": "vocal-dance"}, {"skip_stem_reamp": True},
                        {"skip_mix_cleanup": True}, {"room_preset": "unknown"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.render(**{"room_preset": "balanced", **options})
        samples, sr = sf.read(self.source)
        sf.write(self.stems / "2 Drums.wav", samples[:-1], sr)
        with self.assertRaises(ValueError):
            self.render(room_preset="balanced")
        self.assertFalse(list(self.out.rglob("*.wav")))

    def test_cli_defaults_and_forwards_single_and_batch(self):
        self.source.touch()
        for source in (self.source, self.source.parent):
            for preset in ("off", *PRESETS):
                args = ["deai-master", "--input", str(source), "--out-dir", str(self.out)]
                if preset != "off":
                    args.extend(["--room-preset", preset])
                with self.subTest(source=source, preset=preset), redirect_stdout(io.StringIO()), \
                     patch.object(sys, "argv", args), patch.object(engine, "process_track") as render:
                    engine.main()
                    render.assert_called_once()
                    self.assertEqual(render.call_args.kwargs["room_preset"], preset)


if __name__ == "__main__":
    unittest.main()
