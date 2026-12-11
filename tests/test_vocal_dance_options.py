"""Regressions for the two independent Vocal Dance mix-bus controls."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy import signal

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
for p in (str(TESTS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from test_regression import make_synthetic_fixture  # noqa: E402
from deai_master.cli import engine  # noqa: E402
from deai_master import web_ui  # noqa: E402


class VocalDanceOptionsTests(unittest.TestCase):
    def test_all_four_full_renders_with_default_varispeed(self):
        mix, stems, sr = make_synthetic_fixture("vocal-dance", dur_s=2.0)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            source = root / "input.wav"
            sf.write(source, mix, sr)
            stem_dir = root / "stems"
            stem_dir.mkdir()
            for name, audio in stems.items():
                sf.write(stem_dir / name, audio, sr)
            paths, hashes = set(), set()
            for tone, treble in product((False, True), repeat=2):
                with self.subTest(tone=tone, treble=treble):
                    with patch.object(engine, "section_tonal_lock", wraps=engine.section_tonal_lock) as eq, \
                         patch.object(engine, "reference_aware_air", wraps=engine.reference_aware_air) as air, \
                         patch.object(engine, "vocal_dance_hf_regenerate", wraps=engine.vocal_dance_hf_regenerate) as hf:
                        result = engine.process_track(
                            str(source), str(root / "out"), stems_dir=str(stem_dir),
                            profile="auto", mode="full", bpm=120, oversample=4,
                            force_python_lufs=True,
                            section_tonal_matching=tone, source_aware_treble=treble,
                        )
                    self.assertEqual(result["profile"], "vocal-dance")
                    self.assertAlmostEqual(result["varispeed_pct"], 1.25, places=2)
                    self.assertEqual((result["section_tonal_matching"], result["source_aware_treble"]), (tone, treble))
                    self.assertEqual((eq.call_count, air.call_count), (int(tone), int(treble)))
                    # Both default and source-aware treble must actively invoke HF regeneration on a band-limited mix.
                    self.assertEqual(hf.call_count, 1)
                    self.assertLessEqual(result["proc_tp_dbtp"], -1.0)
                    wav = Path(result["output_wav"])
                    info = sf.info(wav)
                    self.assertEqual((info.subtype, info.channels), ("PCM_24", 2))
                    self.assertFalse(result["any_nan_or_inf"])
                    paths.add(wav)
                    hashes.add(hashlib.sha256(wav.read_bytes()).digest())
            self.assertEqual(len(paths), 4)
            self.assertEqual(len(hashes), 4)

    def test_cli_forwards_independent_options_for_single_and_batch_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            source = Path(tmp) / "mix.wav"
            source.touch()
            for inputs in (source, source.parent):
                for flags, expected in (([], (False, False)), (["--section-tonal-matching"], (True, False)),
                                        (["--source-aware-treble"], (False, True)),
                                        (["--section-tonal-matching", "--source-aware-treble"], (True, True))):
                    with self.subTest(inputs=inputs, flags=flags):
                        with patch.object(sys, "argv", ["deai-master", "--input", str(inputs), *flags]), \
                             patch.object(engine, "process_track") as render:
                            engine.main()
                        render.assert_called_once()
                        args = render.call_args.kwargs
                        self.assertEqual((args["section_tonal_matching"], args["source_aware_treble"]), expected)

    def test_non_vocal_dance_logs_notice_and_ignores_options(self):
        mix, stems, sr = make_synthetic_fixture("electronic", dur_s=2.0)
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(buf):
            root = Path(tmp)
            source = root / "elec.wav"
            sf.write(source, mix, sr)
            result = engine.process_track(
                str(source), str(root / "out"), profile="electronic", mode="full",
                bpm=128, oversample=4, varispeed_pct=0, force_python_lufs=True,
                section_tonal_matching=True, source_aware_treble=True,
            )
        self.assertFalse(result["section_tonal_matching"])
        self.assertFalse(result["source_aware_treble"])
        self.assertNotIn("-Section-Tone", result["output_wav"])
        self.assertNotIn("-Source-Aware-Treble", result["output_wav"])
        self.assertIn("Note: ignoring --section-tonal-matching, --source-aware-treble", buf.getvalue())

    def test_section_match_restores_local_tilt_without_riding_broadband_gain(self):
        sr = 48000
        rng = np.random.default_rng(78)
        for length in (sr * 18 + 541, sr * 6 + 2):
            noise = rng.normal(0, 0.05, length)
            ref = np.column_stack([noise, -noise])
            np.testing.assert_allclose(engine.section_tonal_lock(ref, ref, sr), ref, atol=1e-12)
            np.testing.assert_allclose(
                engine.section_tonal_lock(ref, ref, sr, grid_offset=sr * 2), ref, atol=1e-12
            )

        # Build an 18s stereo pink-spectrum signal with opposite local spectral tilts in first vs second half.
        n_len = sr * 18 + 541
        raw = rng.normal(0, 1.0, n_len)
        spec = np.fft.rfft(raw)
        f_bins = np.fft.rfftfreq(n_len, 1.0 / sr)
        spec[1:] /= np.sqrt(np.maximum(f_bins[1:], 30.0))
        pink = np.fft.irfft(spec, n=n_len)
        pink *= 0.05 / float(np.sqrt(np.mean(pink ** 2)))
        ref = np.column_stack([pink, -pink])
        lo_sos = signal.butter(2, 600.0, btype="lowpass", fs=sr, output="sos")
        hi_sos = signal.butter(2, 3000.0, btype="highpass", fs=sr, output="sos")
        lo_part = signal.sosfiltfilt(lo_sos, ref, axis=0)
        hi_part = signal.sosfiltfilt(hi_sos, ref, axis=0)
        first_half = np.arange(len(ref)) < 9 * sr
        tilted = np.where(first_half[:, None], ref + 0.45 * lo_part - 0.35 * hi_part, ref - 0.35 * lo_part + 0.45 * hi_part)
        matched = engine.section_tonal_lock(tilted, ref, sr)
        for second in (2, 15):
            window = slice(second * sr, (second + 1) * sr)
            f_w, Pr = signal.welch(ref[window], sr, nperseg=4096, axis=0)
            _, Pt = signal.welch(tilted[window], sr, nperseg=4096, axis=0)
            _, Pm = signal.welch(matched[window], sr, nperseg=4096, axis=0)
            Pr, Pt, Pm = Pr.mean(axis=1), Pt.mean(axis=1), Pm.mean(axis=1)
            lo_m = (f_w >= 80.0) & (f_w <= 500.0)
            hi_m = (f_w >= 3200.0) & (f_w <= 12000.0)
            tilt_ref = 10.0 * np.log10(np.sum(Pr[hi_m]) / np.sum(Pr[lo_m]))
            tilt_before = 10.0 * np.log10(np.sum(Pt[hi_m]) / np.sum(Pt[lo_m]))
            tilt_after = 10.0 * np.log10(np.sum(Pm[hi_m]) / np.sum(Pm[lo_m]))
            self.assertLess(abs(tilt_after - tilt_ref), 0.45 * abs(tilt_before - tilt_ref))

        # Pure broadband gain step must be preserved (zero-mean EQ must not undo bus dynamics).
        gain = np.where(first_half, 0.86, 1.16)
        gained = ref * gain[:, None]
        preserved = engine.section_tonal_lock(gained, ref, sr)
        np.testing.assert_allclose(preserved, gained, atol=1e-2)

    def test_treble_response_stereo_invariance_power_and_edge_cases(self):
        sr = 48000
        t = np.arange(sr) / sr
        donor = 0.12 * np.sin(2 * np.pi * 7200 * t)
        full = donor + 0.06 * np.sin(2 * np.pi * 16200 * t)
        full_st = np.column_stack([full, -full])

        # Full-bandwidth signal stays untouched.
        np.testing.assert_array_equal(engine.reference_aware_air(full_st, full_st, sr, 4), full_st)
        # Tonal donor with severe air deficit gets strong adaptive air mix.
        self.assertGreater(engine.source_air_mix(np.column_stack([donor, donor]), sr).mean(), 0.75)
        # Silence and -60 dBFS quiet tonal tails stay gated at 0.0.
        self.assertEqual(engine.source_air_mix(np.zeros_like(full_st), sr).max(), 0.0)
        quiet_tail = (10.0 ** (-60.0 / 20.0)) * np.sin(2 * np.pi * 7200 * t)
        self.assertEqual(engine.source_air_mix(np.column_stack([quiet_tail, quiet_tail]), sr).max(), 0.0)

        # Stereo-invariant sibilance protection: mono (L==R) and stereo (L!=R) noise yield matching low mix.
        rng = np.random.default_rng(123)
        bp = signal.butter(4, [5500.0, 10000.0], btype="bandpass", fs=sr, output="sos")
        n1 = signal.sosfiltfilt(bp, rng.normal(0, 0.1, sr))
        n2 = signal.sosfiltfilt(bp, rng.normal(0, 0.1, sr))
        mono_sib_mix = engine.source_air_mix(np.column_stack([n1, n1]), sr).mean()
        stereo_sib_mix = engine.source_air_mix(np.column_stack([n1, n2]), sr).mean()
        self.assertGreater(mono_sib_mix, 0.10)
        self.assertLess(mono_sib_mix, 0.25)
        self.assertLess(abs(mono_sib_mix - stereo_sib_mix), 0.05)

        # Equal-power blend must not dip >11.2 kHz energy below dry input.
        hp = signal.butter(4, 11200.0, btype="highpass", fs=sr, output="sos")
        x_test = np.column_stack([donor + 0.015 * np.sin(2 * np.pi * 12500 * t),
                                  donor + 0.015 * np.sin(2 * np.pi * 12500 * t)])
        out = engine.reference_aware_air(x_test, x_test, sr, 4)
        dry_hi_rms = float(np.sqrt(np.mean(signal.sosfiltfilt(hp, x_test, axis=0) ** 2)))
        out_hi_rms = float(np.sqrt(np.mean(signal.sosfiltfilt(hp, out, axis=0) ** 2)))
        self.assertGreaterEqual(out_hi_rms, dry_hi_rms * 0.98)

        # Edge cases: empty array, 1D array, 96 kHz, and mismatched ref length.
        self.assertEqual(len(engine.source_air_mix(np.zeros((0, 2)), sr)), 0)
        self.assertGreater(engine.source_air_mix(donor, sr).mean(), 0.75)
        t96 = np.arange(96000) / 96000.0
        donor96 = 0.12 * np.sin(2 * np.pi * 7200 * t96)
        self.assertGreater(engine.source_air_mix(np.column_stack([donor96, donor96]), 96000).mean(), 0.75)
        shorter = engine.reference_aware_air(x_test[:sr // 2], x_test, sr, 4)
        self.assertEqual(shorter.shape, (sr // 2, 2))

    def test_treble_flatness_ignores_silent_and_near_silent_channels(self):
        sr = 48000
        t = np.arange(sr) / sr
        tone = 0.12 * np.sin(2 * np.pi * 7200 * t)
        center = np.column_stack([tone, tone]) / np.sqrt(2)
        expected = engine.source_air_mix(center, sr)
        self.assertGreater(expected.mean(), 0.75)
        noise = np.random.default_rng(27).normal(0, 1e-7, sr)
        for other in (np.zeros_like(tone), noise):
            left = np.column_stack([tone, other])
            for stereo in (left, left[:, ::-1]):
                np.testing.assert_allclose(engine.source_air_mix(stereo, sr), expected, atol=1e-6)

    def test_web_ui_forwards_vocal_dance_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            mix_path = Path(tmp) / "mix.wav"
            mix_path.write_bytes(b"RIFF")
            job_id = "testjob123"
            with web_ui.JOBS_LOCK:
                web_ui.JOBS[job_id] = {
                    "dir": tmp, "mix": str(mix_path), "stems_dir": tmp,
                    "out_dir": tmp, "has_stems": False,
                }
            try:
                fake_res = {
                    "mode": "audition", "profile": "vocal-dance", "elapsed_s": 0.1,
                    "varispeed_pct": 1.25, "bpm": 124.0, "lufs_backend": "python-bs1770",
                    "section_tonal_matching": True, "source_aware_treble": True,
                    "no_limiter": False, "output_wav": str(Path(tmp) / "out.wav"),
                    "pairs": [],
                }
                payload = json.dumps({
                    "job_id": job_id, "mode": "audition", "profile": "vocal-dance",
                    "section_tonal_matching": True, "source_aware_treble": True,
                }).encode("utf-8")

                handler = web_ui.Handler.__new__(web_ui.Handler)
                handler.path = "/api/run"
                handler.headers = {"Content-Length": str(len(payload))}
                handler.rfile = io.BytesIO(payload)
                captured = {}

                def fake_send_json(obj, status=200):
                    captured["status"] = status
                    captured["body"] = obj

                handler._send_json = fake_send_json
                with patch.object(web_ui, "process_track", return_value=fake_res) as mock_run:
                    handler.do_POST()
                mock_run.assert_called_once()
                self.assertEqual(captured["status"], 200)
                self.assertTrue(mock_run.call_args.kwargs["section_tonal_matching"])
                self.assertTrue(mock_run.call_args.kwargs["source_aware_treble"])
                self.assertTrue(captured["body"]["result"]["section_tonal_matching"])
                self.assertTrue(captured["body"]["result"]["source_aware_treble"])
            finally:
                web_ui.JOBS.pop(job_id, None)


if __name__ == "__main__":
    unittest.main()
