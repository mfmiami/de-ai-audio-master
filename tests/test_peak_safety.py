"""True-peak regressions for processed WAVs, independent of the profile DSP."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deai_master.cli import engine  # noqa: E402


class PeakSafetyTests(unittest.TestCase):
    sr = 48000

    def setUp(self):
        # A quarter-rate sine with peaks exactly between sample positions.
        t = np.arange(self.sr) / self.sr
        tone = 0.95 * np.sin(2 * np.pi * 12000 * t + np.pi / 4)
        tone *= np.clip(np.minimum(t, 1 - t) * 20, 0, 1)
        self.audio = np.column_stack([tone * 0.25, tone])
        self.assertLess(np.max(np.abs(self.audio)), 0.87)
        self.assertGreater(self.true_peak(self.audio), -0.5)

    @staticmethod
    def true_peak(audio):
        peak = np.max(np.abs(signal.resample_poly(audio, 8, 1, axis=0)))
        return 20 * np.log10(peak)

    def render(self, audio, mode="full", bypass=False, use_python=True):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            source = Path(tmp) / "tone.wav"
            sf.write(source, audio, self.sr, subtype="PCM_24")
            with patch.object(engine, "transparent_oversampled_ceiling",
                              wraps=engine.transparent_oversampled_ceiling) as ceiling:
                result = engine.process_track(
                    str(source), tmp, mode=mode, audition_ranges="0-1",
                    profile="vocal-dance", bpm=120, varispeed_pct=0, skip_mix_cleanup=True,
                    no_limiter=bypass, force_python_lufs=use_python,
                )
            output, rate = sf.read(result["output_wav"])
            self.assertEqual(rate, self.sr)
            if mode == "audition":
                # The original half is intentionally untouched.
                output = output[-self.sr:]
            self.assertEqual(output.shape, audio.shape)
            return output, ceiling.call_count

    def test_intersample_peak_full_and_audition(self):
        for mode in ("full", "audition"):
            for use_python in ([True, False] if engine._HAS_FFMPEG else [True]):
                with self.subTest(mode=mode, use_python=use_python):
                    output, calls = self.render(self.audio, mode, use_python=use_python)
                    self.assertGreater(calls, 0)
                    self.assertLessEqual(self.true_peak(output), -1.0)

    def test_safe_audio_and_explicit_bypass_are_unlimited(self):
        for audio, bypass in ((self.audio * 0.5, False), (self.audio, True)):
            with self.subTest(bypass=bypass):
                output, calls = self.render(audio, bypass=bypass)
                self.assertEqual(calls, 0)
                np.testing.assert_allclose(output, audio, atol=4e-7)

    def test_peak_decision_follows_loudness_gain(self):
        # Gain matching can push a safe mix over the ceiling or pull a hot one below it.
        with tempfile.TemporaryDirectory() as tmp:
            for gain in (6.0, -6.0):
                audio = self.audio * (0.5 if gain > 0 else 1.0)
                loudness, _, _ = engine.measure_lufs_lra_tp_python(audio, self.sr)
                with self.subTest(gain=gain), patch.object(
                    engine, "transparent_oversampled_ceiling", wraps=engine.transparent_oversampled_ceiling
                ) as ceiling:
                    matched = engine._match_and_protect_peaks(
                        audio, self.sr, loudness + gain, str(Path(tmp) / "meter.wav"),
                        os_factor=4, no_limiter=False, force_python=True, rematch=True,
                    )
                    self.assertEqual(ceiling.called, gain > 0)
                    self.assertLessEqual(self.true_peak(matched), -1.0)

    def test_python_meter_keeps_context_across_chunk_boundary(self):
        audio = np.zeros((524288 + 64, 2))
        audio[524287:524289, 0] = 0.70
        _, _, measured = engine.measure_lufs_lra_tp_python(audio, self.sr)
        self.assertAlmostEqual(measured, self.true_peak(audio), delta=0.05)


if __name__ == "__main__":
    unittest.main()
