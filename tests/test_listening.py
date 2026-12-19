"""Exercise the public listening workflow and its file-level contract."""
from contextlib import redirect_stdout, redirect_stderr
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
from deai_master.comparisons import listening, preview
from test_regression import make_synthetic_fixture


class ListeningTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.out = self.base / "output"
        self.stems = self.base / "Test Stems"
        self.mix = self.base / "Test.wav"
        self.stems.mkdir()
        mix, parts, rate = make_synthetic_fixture("vocal-dance", dur_s=3.6)
        sf.write(self.mix, mix, rate, subtype="PCM_24")
        for name, part in parts.items():
            sf.write(self.stems / name, part, rate, subtype="PCM_24")

    def run_job(self, **options):
        args = dict(mode="preview", fidelity="84", bpm=123, stems_dir=self.stems)
        with redirect_stdout(io.StringIO()):
            return cli.process_track(self.mix, self.out, **{**args, **options})

    def test_selection_and_duplicate_resolution(self):
        rec = dict(version=101, detail=dict(mode="off", reason="fixture"))
        pair = listening._plans("smart", "auto", "adaptive", "84", rec)
        self.assertEqual([p["version"] for p in pair], [101, 84])
        for fidelity, detail, other in [("84", "off", "adaptive"), ("rap", "off", "rap"),
                                         ("73", "off", "73"), ("84", "adaptive", "84")]:
            with self.assertRaisesRegex(ValueError, "same sound"):
                listening._plans(fidelity, "auto", detail, other, rec)
        rec["detail"]["mode"] = "natural-highs"
        for other in ("natural-highs", "vocal-air", "adaptive"):
            a, b = listening._plans("84", "auto", "off", other, rec)
            self.assertEqual(a["version"], b["version"])
            self.assertNotEqual(a["detail"]["mode"], b["detail"]["mode"])

    def test_cli_selects_preview_and_forwards_manual_start(self):
        argv = ["deai-master", "--input", str(self.mix), "--compare-with", "rap",
                "--preview-start", "2.4", "--preview-seconds", "20"]
        with patch.object(sys, "argv", argv), patch.object(cli.engine, "process_track") as run:
            cli.main()
        opts = run.call_args.kwargs
        self.assertEqual((opts["mode"], opts["compare_with"], opts["preview_start"],
                          opts["preview_seconds"]), ("preview", "rap", 2.4, 20))
        for invalid in (["--mode", "full"], ["--mode", "audition"], ["--recommend-only"]):
            with patch.object(sys, "argv", argv + invalid), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    cli.main()
                self.assertEqual(error.exception.code, 2)

    def test_float_reference_preserves_headroom(self):
        signal = np.zeros((48000, 2))
        signal[6000] = (1.125, -1.25)
        sf.write(self.mix, signal, 48000, subtype="FLOAT")
        path = self.base / "reference.wav"
        self.assertEqual(listening._copy_reference(self.mix, path, 4800, 9600), "FLOAT")
        np.testing.assert_array_equal(sf.read(path)[0], signal[4800:14400])

    def test_incompatible_flags_fail_before_rendering(self):
        for kwargs in (dict(fidelity="classic"), dict(no_limiter=True), dict(also_mp3=True),
                       dict(also_float32=True), dict(preview_start=2, mode="full"),
                       dict(mode="audition", compare_with="73"), dict(bpm=float("nan"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_job(**kwargs)
        self.assertEqual(list(self.out.iterdir()), [])

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_short_preview_and_full_cross_profile_comparison(self):
        job = self.run_job(compare_with="rap")
        full = self.run_job(compare_with="rap", mode="full")
        for result in (job, full):
            self.assertTrue(Path(result["dashboard_path"]).is_file())
            info = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
            folder = Path(result["report_path"]).parent
            self.assertEqual([t["version"] for t in info["takes"]], [84, 101])
            self.assertEqual(info["bpm"], 123)
            self.assertIn("lufs", info["original"]["metrics"])
            self.assertEqual(info["frames"], 172800)
            self.assertEqual(info["start_frame"], 0)
            self.assertEqual(info["source_frames"], 172800)
            ref = sf.read(folder / info["original"]["file"])[0]
            np.testing.assert_array_equal(ref, sf.read(self.mix)[0])
            for t in info["takes"]:
                wav = folder / t["file"]
                self.assertEqual(hashlib.sha256(wav.read_bytes()).hexdigest(), t["sha256"])
                self.assertEqual(sf.info(wav).frames, 172800)
                self.assertEqual(sf.info(wav).subtype, "PCM_24")
                self.assertEqual(t["metrics"]["clips"], 0)
                self.assertIn("quality", t["metrics"])
                if info["mode"] == "preview":
                    self.assertIn("Preview", t["file"])
                else:
                    self.assertTrue((folder / t["report"]).exists())
        for clip, whole in zip(job["takes"], full["takes"]):
            self.assertEqual(clip["sha256"], whole["sha256"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_cached_pair_rollback_and_prior_folders(self):
        previous = self.out / "Test-Preview"
        previous.mkdir(parents=True)
        keep = previous / "session.json"
        keep.write_text("saved")
        with patch.object(preview, "session", wraps=preview.session) as sessions:
            result = self.run_job(fidelity="73", compare_with="84")
        self.assertEqual(sessions.call_count, 1)
        self.assertEqual(Path(result["report_path"]).parent.name, "Test-Preview-2")
        self.assertEqual(keep.read_text(), "saved")
        with patch.object(listening, "_render", side_effect=ValueError("render failed")):
            with self.assertRaisesRegex(ValueError, "render failed"):
                self.run_job(compare_with="rap")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["Test-Preview", "Test-Preview-2"])


if __name__ == "__main__":
    unittest.main()
