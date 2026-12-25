"""Focused sessions, local project recovery and monitoring regressions."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from deai_master import cli
from deai_master.comparisons import guidance, inspection, listening, preview
from test_regression import make_synthetic_fixture


class StudioTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        self.mix = self.base / "Tune.wav"
        self.stems = self.base / "Parts"
        self.stems.mkdir()
        mix, parts, sr = make_synthetic_fixture("vocal-dance", dur_s=3.6)
        sf.write(self.mix, mix, sr, subtype="PCM_24")
        for name, part in parts.items():
            sf.write(self.stems / name, part, sr, subtype="PCM_24")
        self.inputs = ["--input", self.mix, "--stems-dir", self.stems]

    def invoke(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        argv = ["deai-master", "--out-dir", self.base / "out", *args]
        with patch.object(sys, "argv", list(map(str, argv))), redirect_stdout(stdout), redirect_stderr(stderr):
            cli.main()
        return stdout.getvalue()

    def assert_invalid(self, *args):
        with self.assertRaises(SystemExit) as failure:
            self.invoke(*args)
        self.assertEqual(failure.exception.code, 2)

    def check_script(self, path):
        if shutil.which("node"):
            js = path.read_text().rsplit("<script>", 1)[1].split("</script>", 1)[0]
            self.assertTrue(js.strip())
            subprocess.run(["node", "--check"], text=True, input=js, check=True)

    def test_passages(self):
        mix = [.6]*40 + [1.]*40 + [.2]*20 + [.9]*20
        picks = preview._focus_points(mix, [1.]*40 + [0.]*80, [0.]*40 + [1.]*40 + [0.]*40, 40)
        self.assertEqual(picks, dict(vocals=0, energy=40, dynamics=80))
        self.assertFalse(preview._focus_points([0.]*120, mix, mix, 40))
        for args in (["--preview-start", "0"], ["--mode", "full"], ["--inspect-stems"]):
            self.assert_invalid(*self.inputs, "--preview-all", *args)

    def test_preflight_fallback_and_offline_report(self):
        args = self.inputs + ["--preview-all", "--difference", "--bpm", "120", "--fidelity", "84"]
        plan = json.loads(self.invoke(*args, "--preflight"))
        self.assertFalse((self.base / "out").exists())
        span, = plan["passages"]
        self.assertEqual((span["focus"], span["fallback_for"]), ("suggested", "all"))
        self.invoke(*args, "--compare-with", "73")
        folder = self.base / "out" / "Tune-Previews"
        entry, = json.loads((folder / "session.json").read_text())["passages"]
        session = json.loads((folder / entry["session"]).read_text())
        self.assertEqual(session["preview"], span)
        for take in session["takes"]:
            self.assertTrue(take["difference"]["monitor_only"])
            self.assertEqual(len(take["listening_guide"]["rows"]), 4)
            diff = folder / "suggested" / take["difference"]["file"]
            self.assertEqual(sf.info(diff).frames, span["frames"])
        self.check_script(folder / entry["dashboard"])

    def test_guidance_uses_signed_cues_and_requires_evidence(self):
        metrics = {k: dict(count=10, db=.23) for k in guidance.GUIDES}
        metrics["drums"]["count"] = 1
        changes = [dict(kind=k, db=-.7, time=1.5) for k in ("tone", "drums")]
        data = dict(quality=dict(metrics=metrics, highlights=changes), clips=0, peak8=-1.1)
        peer = dict(quality=dict(metrics={k: dict(count=8, db=.18) for k in metrics}))
        guide = guidance.recommend(data, peer, 12)
        self.assertEqual(guide["focus"]["song_seconds"], 13.5)
        self.assertEqual(guide["focus"]["closer"], "peer")
        self.assertIn("darker", guide["focus"]["tip"])
        self.assertEqual(guide["rows"][0]["status"], "limited")
        self.assertNotIn("closer", guide["rows"][0])
        self.assertFalse(guide["safety_warning"])
        self.assertTrue(guidance.recommend(dict(data, clips=1))["safety_warning"])
        self.assertTrue(guidance.recommend(dict(data, dbtp=.1))["safety_warning"])
        self.assertTrue(guidance.recommend(dict(quality=data["quality"]))["safety_warning"])

    def test_difference_null_and_peak_bound(self):
        x = np.full((48001, 2), .9375)
        a = dict(file="X.wav", metrics=dict(lufs=-10))
        b = dict(file="Y.wav", metrics=dict(lufs=-10 - 20*np.log10(2)))
        sf.write(self.base / "X.wav", x, 48000, subtype="PCM_24")
        for sign in (1, -1):
            sf.write(self.base / "Y.wav", sign*x/2, 48000, subtype="PCM_24")
            report = listening._difference(self.base, a, b, str(sign))
            path = self.base / report["file"]
            peak = np.max(np.abs(sf.read(path)[0]))
            self.assertEqual(sf.info(path).subtype, "PCM_24")
            self.assertLessEqual(peak, 1.2e-7 if sign == 1 else .950001)
            if sign < 0:
                self.assertGreater(peak, .85)
        sf.write(self.base / "Y.wav", x[:-1], 48000)
        with self.assertRaisesRegex(ValueError, "matching"):
            listening._difference(self.base, a, b, "Z")

    def test_project_relink_overrides_and_presets(self):
        project, preset = self.base / "state.json", self.base / "config.json"
        with patch.object(cli.engine, "process_track"):
            self.invoke(*self.inputs, "--save-project", project, "--save-preset", preset,
                        "--preview-start", "0", "--preview-seconds", "20", "--fidelity", "73")
        self.assertNotIn("Tune", preset.read_text())
        self.assertNotIn("preview_start", json.loads(preset.read_text())["settings"])
        self.assert_invalid(*self.inputs, "--save-project", project)
        self.assert_invalid("--project", project, "--preset", preset)
        self.assert_invalid("--project", preset)
        self.assert_invalid(*self.inputs, "--save-project", project.with_suffix(".wav"))
        new = self.base / "Moved.wav"
        self.mix.rename(new)
        self.assert_invalid("--project", project, "--preflight")
        linked = ["--project", project, "--input", new]
        with patch.object(cli.engine, "process_track") as run:
            self.invoke(*linked, "--preview-all")
            self.assertEqual(run.call_args.kwargs["preview_focus"], "all")
            self.assertIsNone(run.call_args.kwargs["preview_start"])
            self.invoke(*linked, "--mode", "full", "--fidelity", "84")
            options = run.call_args.kwargs
            self.assertEqual((options["mode"], options["fidelity"]), ("full", "84"))
            self.assertIsNone(options["preview_seconds"])
            self.assertTrue(options["dashboard"])
            focused = self.base / "vocals.json"
            self.invoke(*linked, "--preview-focus", "vocals", "--save-project", focused)
            self.invoke("--project", focused, "--preview-all")
            self.assertEqual(run.call_args.kwargs["preview_focus"], "all")
            self.invoke("--input", new, "--stems-dir", self.stems, "--preset", preset)
            self.assertEqual(run.call_args.kwargs["fidelity"], "73")
        with next(self.stems.glob("*.wav")).open("ab") as f:
            f.write(b"changed")
        self.assert_invalid(*linked, "--preflight")

    def test_reject_untrusted_options(self):
        path = self.base / "bad.json"
        for key, value in (("out_dir", "elsewhere"), ("dashboard", "1"), ("bpm", float("nan")),
                           ("preview_focus", "not-a-focus"), ("stem_role", [])):
            path.write_text(json.dumps(dict(format="deai-cli-preset-1", settings={key: value})))
            self.assert_invalid(*self.inputs, "--preset", path, "--preflight")

    def test_inspection_sum_and_flags(self):
        signal = np.zeros((96001, 2))
        signal[-1, 1] = -1
        sf.write(self.mix, signal, 48000, subtype="PCM_24")
        silent = self.base / "silent.wav"
        sf.write(silent, signal*0, 48000)
        monitor = self.base / "monitor"
        result = inspection._scan([self.mix, self.mix, silent], [{}, {}, {}], len(signal), monitor)
        self.assertTrue(result["exact_sum"])
        self.assertEqual(result["tracks"][1]["full_scale_samples"], 1)
        self.assertIn("Silent", result["tracks"][2]["warnings"])
        self.assertTrue((monitor / "1.js").exists())

    def test_inspection_html(self):
        title = self.mix.with_name("Tune<&>.wav")
        self.mix.rename(title)
        self.invoke("--input", title, "--stems-dir", self.stems, "--inspect-stems")
        page, = (self.base / "out").glob("*-Inspection/Inspect.html")
        self.assertNotIn("Tune<&>", page.read_text())
        self.assertNotIn(str(self.base), page.read_text())
        self.check_script(page)
        self.assertTrue((page.parent / "inspection.json").is_file())
