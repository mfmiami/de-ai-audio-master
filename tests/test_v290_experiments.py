"""Regression checks for the optional Vocal Dance comparisons."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import soundfile as sf

from deai_master import _engine as dsp
from experiments.v290 import clarity, common, contour, groove, metrics
from experiments.v290.common import SR
from experiments.v290.render import Session, Stems
from test_regression import make_synthetic_fixture


class ComparisonTests(unittest.TestCase):
    def test_dither_matches_engine_across_blocks(self):
        audio = np.random.default_rng(77).normal(0, .05, size=(SR + 137, 2))
        with tempfile.TemporaryDirectory() as folder, io.BytesIO() as data:
            path = Path(folder) / "reference.wav"
            dsp.write_wav_24bit_tpdf(path, audio, SR, seed=2903)
            common.print_wav(data, audio, 2903)
            self.assertEqual(data.getvalue(), path.read_bytes())

    def test_time_map_matches_vocal_dance(self):
        _, pos = dsp.stereo_linked_lanczos8_timing_breath(
            np.zeros((SR, 2)), SR, max_rate=.0009, varispeed_pct=0.,
            seed=2026 + 5145, return_positions=True)
        np.testing.assert_allclose(common.positions(SR), pos, rtol=0, atol=1e-9)

    def test_warp_keeps_channels_linked(self):
        samples = np.sin(np.arange(25000) * .05)
        audio = np.column_stack([samples, -samples])
        t = np.arange(len(samples)) + .3 * samples
        output = contour.warp(audio, t)
        np.testing.assert_array_equal(output[:, 0], -output[:, 1])
        self.assertGreater(np.max(abs(output - audio)), .001)

    def test_balance_has_no_seams(self):
        y = np.random.default_rng(3).normal(0, .05, (8 * SR, 2))
        x = .75 * y + .25 * y[:, ::-1]
        expected = clarity.shape(x, y)
        self.assertGreater(np.max(abs(expected - y)), .001)
        np.testing.assert_allclose(clarity.balance(x, y), expected, rtol=0, atol=1e-10)

    def test_beat_anchors_and_timing_limits(self):
        pos = np.arange(17 * SR, dtype=float)
        beats = np.arange(0., 17000., 500.)
        for k, step, amount in [(39, 32, 3.4), (40, 2, -.17)]:
            with self.subTest(version=k):
                _, mapped = groove.grid_map(k, pos, beats, backbeat_start=2.)
                anchors = (beats[::step] * SR / 1000).astype(int)
                np.testing.assert_array_equal(mapped[anchors], anchors)
                self.assertEqual(mapped[-1], pos[-1])
                self.assertTrue(np.all(np.diff(mapped) > 0))
                self.assertLessEqual(np.max(abs(1200 * np.log2(np.diff(mapped)))), 3.5)
                self.assertAlmostEqual(np.max(abs(mapped - pos)) * 1000 / SR, abs(amount))
                if k == 40:
                    np.testing.assert_array_equal(mapped[:2 * SR], pos[:2 * SR])

    def test_rejects_missing_kick_grid(self):
        with self.assertRaisesRegex(ValueError, "kick anchors"):
            groove.kick_grid(np.zeros((2 * SR, 2)), 128)

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg for EBU R128 metering")
    def test_true_peak_in_last_partial_block(self):
        x = np.random.default_rng(3).normal(0, .02, (2 * SR + 960, 2))
        x[-480] = .98
        before, full = common.meter(x[:-960]), common.meter(x)
        self.assertGreater(full["dbtp"], -1.)
        self.assertLess(before["dbtp"], -10.)
        self.assertEqual(full["lufs"], before["lufs"])
        self.assertEqual(full["lra"], before["lra"])

    def test_metrics_use_null_for_absent_events(self):
        x = np.random.default_rng(13).normal(0, .03, (2 * SR, 2))
        quiet = np.zeros_like(x)
        pos = np.arange(len(x))
        result = metrics.measure(x, x, quiet, quiet, pos)
        self.assertEqual(result["tone"], 0.)
        self.assertEqual(result["hits"], 0)
        self.assertIsNone(result["drum90"])
        self.assertIsNone(result["onset"])
        json.dumps(result, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "monotonic"):
            metrics.measure(x, x, quiet, quiet, pos[::-1])

    def test_rejects_mismatched_and_ambiguous_stems(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            audio = np.zeros((SR, 2))
            sf.write(folder / "Drums.wav", audio, SR)
            sf.write(folder / "Lead Vocals.wav", audio[:-1], SR)
            with self.assertRaisesRegex(ValueError, "length"):
                Stems(folder, SR)
            sf.write(folder / "Lead Vocals.wav", audio, SR)
            sf.write(folder / "More Drums.wav", audio, SR)
            with self.assertRaisesRegex(ValueError, "one drums"):
                Stems(folder, SR)

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg for EBU R128 metering")
    def test_full_print_and_no_overwrite(self):
        audio, tracks, rate = make_synthetic_fixture("vocal-dance")
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            stems = folder / "stems"
            stems.mkdir()
            for name, track in tracks.items():
                sf.write(stems / name, track, rate, subtype="PCM_24")
            source = folder / "input.wav"
            sf.write(source, audio, rate, subtype="PCM_24")
            session = Session(source, stems, 128)
            session.export(38, folder)
            wav = folder / "38.wav"
            info = sf.info(wav)
            self.assertEqual((info.frames, info.samplerate, info.channels, info.subtype),
                             (len(audio), rate, 2, "PCM_24"))
            result = json.loads((folder / "38.json").read_text())
            self.assertEqual(result["sha256"], hashlib.sha256(wav.read_bytes()).hexdigest())
            self.assertLessEqual(abs(result["metrics"]["lufs"] - session.target), .05)
            self.assertLessEqual(result["metrics"]["peak8"], -1.)
            self.assertEqual(result["metrics"]["clips"], 0)
            with self.assertRaises(FileExistsError):
                session.export(38, folder)


if __name__ == "__main__":
    unittest.main()
