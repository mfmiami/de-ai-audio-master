"""End-to-end selection, audition and export checks with synthetic audio."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from deai_master import cli
from deai_master.comparisons import __main__ as compare, mastering
from deai_master.comparisons.common import meter
from deai_master.comparisons.render import Session, SR
from test_regression import make_synthetic_fixture


class FidelitySelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mix = self.root / "A. song.wav"
        self.stems = self.root / "A. song Stems"
        self.stems.mkdir()
        self.out = self.root / "out"
        x, parts, sr = make_synthetic_fixture("vocal-dance", dur_s=2.4)
        for name, stem in parts.items():
            sf.write(self.stems / name, stem, sr, subtype="PCM_24")
        sf.write(self.mix, x, sr, subtype="PCM_24")

    def process(self, **kwargs):
        options = dict(stems_dir=self.stems, profile="vocal-dance", mode="full", bpm=128)
        with redirect_stdout(io.StringIO()):
            return cli.process_track(self.mix, self.out, **{**options, **kwargs})

    def test_comparison_defaults_to_84_and_keeps_order_and_explicit_choices(self):
        for flags, expected in [([], [84]), (["--versions", "73"], [73]),
                                (["--versions", "73", "84", "73", "7"], [73, 84, 7])]:
            args = ["compare", "--input", str(self.mix), "--stems-dir", str(self.stems),
                    "--bpm", "128", "--out-dir", str(self.out), *flags]
            with (patch.object(sys, "argv", args), patch.object(compare, "Session") as session,
                  patch.object(compare.shutil, "which", return_value="ffmpeg"),
                  patch.object(compare, "_print_comparison"), redirect_stdout(io.StringIO())):
                session.return_value.export.return_value = {"lufs": -12., "peak8": -1.2}
                compare.main()
                self.assertEqual([c.args[0] for c in session.return_value.export.call_args_list],
                                 expected)

    def test_cli_and_batch_forward_the_finish(self):
        for source in (self.mix, self.root):
            for option in ("auto", "84", "73", "classic", "rap"):
                args = ["master", "--input", str(source), "--out-dir", str(self.out)]
                if option != "auto":
                    args += ["--fidelity", option]
                with (patch.object(sys, "argv", args), patch.object(cli.engine, "process_track") as run,
                      redirect_stdout(io.StringIO())):
                    cli.main()
                    run.assert_called_once()
                    self.assertEqual(run.call_args.kwargs["fidelity"], option)
                    if source == self.root:
                        self.assertEqual(Path(run.call_args.kwargs["stems_dir"]), self.stems)

    def test_invalid_or_conflicting_choices_are_rejected(self):
        for options in (dict(fidelity="wrong"), dict(stems_dir=None), dict(profile="hiphop"),
                        dict(oversample=4), dict(varispeed_pct=1.25), dict(room_preset="balanced"),
                        dict(skip_stem_reamp=True), dict(skip_mix_cleanup=True),
                        dict(force_python_lufs=True), dict(seed=88), dict(bpm=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.process(**{"fidelity": "84", **options})
        self.assertFalse(list(self.out.glob("*")))

    def test_single_file_and_missing_ffmpeg_never_mislabel_an_explicit_request(self):
        for disabled in (patch.object(cli.engine, "_fidelity_runner", return_value=None),
                         patch.object(cli.engine, "_HAS_FFMPEG", False)):
            with disabled, self.assertRaisesRegex(ValueError, "FFmpeg|complete package"):
                self.process(fidelity="73")
        self.assertFalse(list(self.out.glob("*")))

    def test_classic_and_manual_controls_keep_previous_behavior(self):
        for options in (dict(fidelity="classic"), dict(section_tonal_matching=True),
                        dict(room_preset="balanced"), dict(profile="acoustic")):
            with (self.subTest(options=options), patch.object(cli.engine, "_fidelity_runner") as run,
                  patch.object(cli.engine, "read_stems_folder", side_effect=InterruptedError),
                  self.assertRaises(InterruptedError)):
                self.process(**options)
            run.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_master_and_companion_use_identical_pcm_and_measurements(self):
        with redirect_stdout(io.StringIO()):
            baseline = Session(self.mix, self.stems, 128.0)
            for k in (84, 73):
                baseline.export(k, self.root)
                # An explicit finish selects Vocal Dance even if Auto would disagree.
                if k == 73:
                    with patch.object(cli.engine, "detect_profile_from_stems") as detect:
                        res = self.process(profile="auto", fidelity="73", also_float32=True)
                        detect.assert_not_called()
                else:
                    res = self.process(profile="auto")
                self.assertEqual(res["fidelity"], str(k))
                self.assertEqual(res["profile"], "vocal-dance")
                self.assertEqual(res["varispeed_pct"], 0.)
                self.assertEqual(res["room_rms_ratio"], .16)
                self.assertTrue(res["no_limiter"] and res["transient_protection"])
                self.assertEqual(len(res["stem_details"]), 6)
                self.assertEqual(len(res["spot_checks"]), 4)
                self.assertEqual(res["metrics"]["clips"], 0)
                wav, report = Path(res["output_wav"]), Path(res["report_path"])
                self.assertEqual(wav.read_bytes(), (self.root / f"{k}.wav").read_bytes())
                self.assertEqual(report.read_bytes(), (self.root / f"{k}.json").read_bytes())
                self.assertEqual(res["sha256"], hashlib.sha256(wav.read_bytes()).hexdigest())
                json.dumps(res, allow_nan=False)
                if k == 73:
                    self.assertEqual(sf.info(res["float32_wav"]).subtype, "FLOAT")
                    np.testing.assert_array_equal(sf.read(wav)[0], sf.read(res["float32_wav"])[0])

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_full_context_audition_has_matched_pairs_and_writes_no_master(self):
        for choice, k in [("auto", "84"), ("73", "73")]:
            res = self.process(fidelity=choice, mode="audition", audition_ranges="0-0.8,1-2")
            self.assertEqual(res["fidelity"], k)
            audio = Path(res["output_wav"])
            self.assertEqual(sf.info(audio).subtype, "PCM_24")
            y, sr = sf.read(audio)
            self.assertEqual(sr, SR)
            self.assertEqual(len(y), round((.8 * 2 + 1. * 2 + 4.) * SR))
            for p in res["pairs"]:
                a, b = (round(t * sr) for t in p["orig_at_s"])
                c, d = (round(t * sr) for t in p["proc_at_s"])
                np.testing.assert_array_equal(y[b:c], 0.)
                self.assertEqual(c - b, SR)
                self.assertEqual(b - a, d - c)
                self.assertFalse(np.array_equal(y[a:b], y[c:d]))
                self.assertEqual(meter(y[a:b])["lufs"], p["orig_lufs"])
                self.assertEqual(meter(y[c:d])["lufs"], p["proc_lufs"])
                self.assertLessEqual(abs(p["orig_lufs"] - p["proc_lufs"]), .05)
                self.assertLessEqual(max(p["orig_tp"], p["proc_tp"]), -1.)
        self.assertEqual(len(list(self.out.iterdir())), 2)

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_default_does_not_retry_on_a_failed_safety_check(self):
        with (patch.object(Session, "checked_render", side_effect=ValueError("failed peak check")),
              self.assertRaisesRegex(ValueError, "peak check")):
            self.process()
        self.assertFalse(list(self.out.iterdir()))

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_estimate_tempo_and_preserve_previous_output(self):
        self.out.mkdir()
        old = self.out / "A. song-Vocal-Dance-84-24bit-48kHz.json"
        old.write_text("keep me")
        with patch.object(cli.engine, "estimate_bpm", return_value=111.5) as tempo:
            result = self.process(bpm=None, fidelity=84)
        tempo.assert_called_once()
        self.assertEqual(result["bpm"], 111.5)
        self.assertEqual(old.read_text(), "keep me")
        self.assertNotEqual(old, Path(result["report_path"]))

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_missing_roles_or_incompatible_rate_fall_back_only_in_auto(self):
        (self.stems / "0 Lead Vocals.wav").unlink()
        with self.assertRaisesRegex(ValueError, "lead"):
            self.process(fidelity="73")
        with (patch.object(cli.engine, "read_stems_folder", side_effect=InterruptedError),
              self.assertRaises(InterruptedError)):
            self.process()
        sf.write(self.mix, np.zeros((2 * 44100, 2)), 44100)
        with self.assertRaisesRegex(ValueError, "48 kHz"):
            self.process(fidelity="84")

    def test_auto_audition_keeps_a_final_partial_tenth(self):
        frames = 2 * SR + 960
        self.assertEqual(mastering._ranges(np.zeros((frames, 2)), "auto"), [(0, frames)])

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_unsafe_shape_or_samples_stop_both_modes(self):
        s = Session(self.mix, self.stems, 128)
        invalid = s.x.copy()
        invalid[-2, 0] = np.nan
        for y in (s.x[:-1], invalid):
            with (patch.object(s, "render", return_value=(y, s.pos)),
                  self.assertRaisesRegex(ValueError, "invalid audio or length")):
                s.checked_render(84)

    def test_bad_audition_ranges_stop_before_processing(self):
        for ranges in ("0-0.1", "2-1", "5-14", "nan-2", "1-inf", "a", "0-", "0-1-2"):
            with self.subTest(ranges=ranges), self.assertRaises(ValueError):
                mastering._ranges(np.zeros((SR, 2)), ranges)


if __name__ == "__main__":
    unittest.main()
