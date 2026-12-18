"""Regression tests for the explicit rap finish. No uploaded audio is used."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from deai_master import cli
from deai_master.comparisons import dsp, rap, rap_partition
from test_regression import make_synthetic_fixture


class RapSelectionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.mix = root / "mix.wav"
        self.parts = root / "stems"
        self.out = root / "out"
        self.parts.mkdir()
        audio, stems, sr = make_synthetic_fixture("hiphop", dur_s=3.6)
        sf.write(self.mix, audio, sr, subtype="PCM_24")
        for name, data in stems.items():
            sf.write(self.parts / name, data, sr, subtype="PCM_24")

    def process(self, **kw):
        defaults = dict(profile="hiphop", stems_dir=self.parts, fidelity="rap", mode="full")
        with redirect_stdout(io.StringIO()):
            return cli.process_track(self.mix, self.out, **{**defaults, **kw})

    def test_rap_incompatible_with_unrelated_profiles(self):
        for style in ("rock", "acoustic", "electronic", "vocal-dance"):
            with self.subTest(style=style), self.assertRaises(ValueError):
                self.process(profile=style)
        self.assertFalse(list(self.out.glob("*")))

    def test_rap_needs_alignment_and_original_speed(self):
        for opts in (dict(stems_dir=None), dict(oversample=4), dict(varispeed_pct=1.1),
                     dict(skip_mix_cleanup=True), dict(room_preset="balanced"),
                     dict(skip_stem_reamp=True), dict(force_python_lufs=True),
                     dict(seed=123), dict(bpm=0.)):
            with self.subTest(options=opts), self.assertRaises(ValueError):
                self.process(**opts)
        self.assertFalse(list(self.out.glob("*")))

    def test_old_defaults_never_call_the_rap_renderer(self):
        with patch.object(rap, "master", side_effect=AssertionError("rap invoked")), \
             patch.object(dsp, "read_stems_folder", side_effect=InterruptedError):
            for profile in ("auto", "hiphop", "rock", "acoustic", "electronic"):
                with self.subTest(profile=profile), self.assertRaises(InterruptedError):
                    self.process(profile=profile, fidelity="auto")

    def test_explicit_rap_never_falls_back_if_dependencies_are_missing(self):
        with patch.object(cli.engine, "_fidelity_runner", return_value=None):
            with self.assertRaisesRegex(ValueError, "complete package"):
                self.process()
        with patch.object(cli.engine, "_HAS_FFMPEG", False):
            with self.assertRaisesRegex(ValueError, "FFmpeg"):
                self.process()
        self.assertFalse(list(self.out.glob("*")))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg needed")
    def test_mono_stem_error_identifies_the_file(self):
        file = next(self.parts.glob("*Drums.wav"))
        audio, sr = sf.read(file)
        sf.write(file, audio[:, 0], sr)
        with self.assertRaisesRegex(ValueError, "stereo stem.*Drums"):
            self.process()
        self.assertFalse(list(self.out.glob("*")))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg needed")
    def test_cli_single_and_portable_batch_agree(self):
        root = Path(__file__).resolve().parents[1]
        script = root / "ai-audio-clean-master" / "scripts" / "clean_analog_master.py"
        stems = self.parts.rename(self.mix.with_name(self.mix.stem + " Stems"))
        single, batch = self.out / "single", self.out / "batch"
        runs = [
            ["-m", "deai_master.cli", "--input", self.mix, "--stems-dir", stems,
             "--out-dir", single, "--profile", "hiphop"],
            [script, "--input", self.mix.parent, "--out-dir", batch],
        ]
        for args in runs:
            run = subprocess.run([sys.executable, *args, "--fidelity", "rap", "--mode", "full"],
                                 cwd=root, capture_output=True, text=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("Rap Focus", run.stdout)
        outputs = []
        for directory in (single, batch / self.mix.stem):
            wav, = directory.glob("*-Rap-Focus-24bit-48kHz.wav")
            report = json.loads(wav.with_suffix(".json").read_text())
            self.assertEqual(report["fidelity"], "rap")
            self.assertEqual(report["profile"], "hiphop")
            self.assertEqual(report["varispeed_pct"], 0)
            self.assertEqual(report["sha256"], hashlib.sha256(wav.read_bytes()).hexdigest())
            outputs.append(report["sha256"])
        self.assertEqual(outputs[0], outputs[1])

    def test_drift_and_wrong_take(self):
        rng = np.random.default_rng(5)
        mix = rng.normal(0, .05, (192000, 2))
        shifted = mix.copy()
        shifted[64000:128000] = np.roll(shifted[64000:128000], 5, axis=0)
        for stems in (shifted, rng.normal(size=mix.shape), np.zeros_like(mix)):
            with self.assertRaisesRegex(ValueError, "line up"):
                rap.alignment(mix, {"take": stems})

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg needed")
    def test_explicit_render_and_audition(self):
        result = self.process(bpm=146.)
        self.assertEqual((result["profile"], result["fidelity"]), ("hiphop", "rap"))
        path = Path(result["output_wav"])
        data = json.loads(path.with_suffix(".json").read_text())
        audio, rate = sf.read(path)
        self.assertEqual(data["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(sf.info(path).subtype, "PCM_24")
        self.assertEqual(rate, 48000)
        self.assertEqual(audio.shape, (sf.info(self.mix).frames, 2))
        self.assertTrue(np.all(audio[[0, -1]] == 0))
        self.assertEqual(data["varispeed_pct"], 0)
        self.assertEqual(data["bpm"], 146.)
        self.assertEqual(data["wet_ratio"], .148)
        self.assertEqual(data["reamp_buses"], 4)
        self.assertEqual(data["metrics"]["clips"], 0)
        self.assertLessEqual(max(data["metrics"]["peak8"], data["metrics"]["dbtp"]), -1.)
        self.assertAlmostEqual(data["target_lufs"], data["metrics"]["lufs"], delta=.05)
        audition = self.process(mode="audition", profile="auto", audition_ranges="0.2-1.2")
        self.assertEqual(len(audition["pairs"]), 1)
        self.assertEqual(sf.info(audition["output_wav"]).frames, 3 * 48000)
        self.assertEqual(data["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg needed")
    def test_peak_failure_never_falls_back_or_leaves_a_wav(self):
        with patch.object(rap.RapSession, "render", return_value=(
                np.ones((172800, 2)), np.arange(172800))):
            with self.assertRaises(ValueError):
                self.process()
        self.assertFalse(list(self.out.glob("*")))


class RapPartitionTests(unittest.TestCase):
    def test_chunk_boundaries_and_partial_last_hop(self):
        mix, stems, sr = make_synthetic_fixture("hiphop", dur_s=2.02, seed=299)
        saved = {key: value.copy() for key, value in stems.items()}
        with redirect_stdout(io.StringIO()):
            expected = dsp.split_4way_hiphop_wiener(mix, sr, stems)
        for size in (21, 256):
            with self.subTest(hops=size):
                actual = rap_partition.partition(mix, stems, hops=size)
                for old, new in zip(expected, actual, strict=True):
                    np.testing.assert_allclose(old, new, atol=1.e-13, rtol=0)
                for key in stems:
                    np.testing.assert_array_equal(saved[key], stems[key])

    def test_hats_and_808_routing(self):
        x = np.zeros((10, 2))
        parts = {n: x + i for i, n in enumerate(
            ["Lead vocal", "BGV", "Hi-hat", "808", "Electric piano"], 1)}
        for part, expected in zip(rap_partition._buses(x, parts), (3, 3, 4, 5), strict=True):
            np.testing.assert_array_equal(part, x + expected)

    def test_stable_hat_pulse_with_a_syncopated_kick(self):
        sr = 48000
        t = np.arange(16 * sr) / sr
        beat = t * 146. / 60.
        hat = .1 * np.sin(2 * np.pi * 6500 * t) * np.exp(-38. * (beat % 1.))
        kick = .45 * np.sin(2 * np.pi * 61 * t) * np.exp(-18. * ((t * 91.2 / 60.) % 1.))
        drums = np.column_stack([hat + kick, hat + kick])
        self.assertAlmostEqual(rap.tempo(drums, drums), 146., delta=.1)


if __name__ == "__main__":
    unittest.main()
