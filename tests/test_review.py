"""Regression tests for the offline shootout, monitoring and preview comparisons."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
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
from deai_master.comparisons import consistency, listening, player, preview, review
from test_regression import make_synthetic_fixture


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mix = self.root / "Test.wav"
        self.stems = self.root / "Matched"
        self.stems.mkdir()
        self.out = self.root / "out"
        mix, parts, rate = make_synthetic_fixture("vocal-dance", dur_s=3.6)
        sf.write(self.mix, mix, rate, subtype="PCM_24")
        for name, part in parts.items():
            sf.write(self.stems / name, part, rate, subtype="PCM_24")
        self.inputs = ["--input", self.mix, "--stems-dir", self.stems]

    def invoke(self, *options):
        argv = ["deai-master", "--out-dir", self.out, *options]
        stdout = io.StringIO()
        with patch.object(sys, "argv", list(map(str, argv))), redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            cli.main()
        return stdout.getvalue()

    def test_shootout_plan_and_invalid_combinations(self):
        plan = json.loads(self.invoke(*self.inputs, "--shootout", "--preflight"))
        span, = plan["passages"]
        self.assertEqual((span["focus"], span["fallback_for"]), ("suggested", "all"))
        self.assertEqual(plan["shootout"], dict(presets=[84, 73, 101], detail="off", previews=3))
        for args in (["--mode", "full"], ["--difference"], ["--fidelity", "84"], ["--detail", "adaptive"],
                     ["--recommend-only"], ["--compare-with", "73"], ["--inspect-stems"],
                     ["--check-preview", "somewhere"], ["--mp3"], ["--varispeed-pct", "1", "--preflight"],
                     ["--oversample", "4", "--preflight"], ["--bpm", "nan", "--preflight"]):
            with self.subTest(options=args), self.assertRaises(SystemExit) as e:
                self.invoke(*self.inputs, "--shootout", *args)
            self.assertEqual(e.exception.code, 2)
        with self.assertRaises(SystemExit):
            self.invoke(*self.inputs, "--check-preview", self.root, "--mode", "preview")
        self.assertFalse(self.out.exists())

    def test_manual_shootout_and_promotion(self):
        project = self.root / "project.json"
        with patch.object(cli.engine, "process_track") as run:
            self.invoke(*self.inputs, "--shootout", "--preview-start", ".4", "--save-project", project)
            args = run.call_args.kwargs
            self.assertIsNone(args["preview_focus"])
            self.assertTrue(args["shootout"])
            self.invoke("--project", project)
            self.assertTrue(run.call_args.kwargs["shootout"])
            self.invoke("--project", project, "--check-preview", self.root, "--fidelity", "73")
            args = run.call_args.kwargs
            self.assertEqual((args["fidelity"], args["mode"], args["dashboard"]), ("73", "full", True))
            self.assertFalse(args["shootout"])
            self.assertIsNone(args["preview_start"])
            self.assertEqual(args["check_preview"], str(self.root))

    def test_checking_one_take_overrides_a_saved_pair(self):
        project = self.root / "project.json"
        with patch.object(cli.engine, "process_track") as run:
            self.invoke(*self.inputs, "--preview-all", "--fidelity", "84", "--detail", "vocal-air",
                        "--compare-with", "rap", "--save-project", project)
            self.invoke("--project", project, "--fidelity", "rap", "--check-preview", "Previews")
            opts = run.call_args.kwargs
            self.assertIsNone(opts["compare_with"])
            self.assertEqual((opts["detail"], opts["preview_focus"], opts["mode"]), ("off", None, "full"))

    def test_input_identity_uses_content_and_roles(self):
        def identity():
            return consistency.fingerprint(self.mix, self.stems)
        key = identity()
        renamed = self.root / "Other.wav"
        shutil.copyfile(self.mix, renamed)
        self.assertEqual(key, consistency.fingerprint(renamed, self.stems))
        part = self.stems / "7 Synth.wav"
        moved = part.rename(self.stems / "7 Guitar.wav")
        self.assertNotEqual(key, identity())
        moved.rename(part)
        with sf.SoundFile(part, "r+") as f:
            f.seek(400)
            f.write(np.array([[.5, .5]]))
        self.assertNotEqual(key, identity())

    def test_thresholds_and_insufficient_observations(self):
        q = dict(metrics=dict(drums=dict(count=3, db=1.), vocals=dict(count=2, db=4.5),
                              width=dict(count=6, db=1.5)))
        stats = consistency.summarize(-12., -12.5, q)
        self.assertEqual(stats["readings"]["loudness"], -.5)
        self.assertEqual(stats["flags"], ["loudness", "drums", "width"])
        self.assertEqual(stats["limited"], ["vocals"])
        self.assertIsNone(stats["readings"]["vocals"])
        q["metrics"].update(drums=dict(count=3, db=.9999), vocals=dict(count=3, db=0.),
                            width=dict(count=5, db=1.6))
        stats = consistency.summarize(-12., -11.501, q)
        self.assertEqual(stats["flags"], [])
        self.assertEqual(stats["limited"], ["width"])

    def fixture(self):
        info = sf.info(self.mix)
        n = info.frames
        plan = dict(version=84, detail=dict(mode="off"), name="Drum Match")
        name = "A-Drum-Match-Preview.wav"
        wav = self.root / name
        shutil.copyfile(self.mix, wav)
        take = dict(plan, frames=n, file=name, sha256=hashlib.sha256(wav.read_bytes()).hexdigest())
        doc = dict(engine=consistency.ENGINE, mode="preview", frames=n, start_frame=0, source_frames=n,
                   bpm=120., varispeed_pct=0, bit_depth=24, sample_rate=48000,
                   input_sha256="example", takes=[take], preview=preview._span(n, 0, n))
        take["preview_id"] = consistency.stamp(doc, take)
        return plan, doc

    def test_check_rejects_stale_and_malformed_previews(self):
        plan, doc = self.fixture()
        path = self.root / "session.json"

        def read(rec):
            path.write_text(json.dumps(rec))
            return consistency.matches(self.root, "example", doc["frames"], 120., [plan])

        self.assertEqual(len(read(doc)), 1)
        for key, value in (("bpm", 123), ("engine", "old"), ("frames", 48000), ("start_frame", 5),
                           ("bit_depth", 16), ("sample_rate", 44100), ("input_sha256", "changed"),
                           ("source_frames", 35), ("preview", None), ("takes", []), ("mode", "full"),
                           ("takes", [doc["takes"][0]]*2), ("passages", []), ("passages", [None])):
            with self.subTest(field=key), self.assertRaises(ValueError):
                read(dict(doc, **{key: value}))
        for key, value in (("version", 73), ("detail", dict(mode="vocal-air")), ("file", "../A-Preview.wav"),
                           ("sha256", "00"), ("preview_id", "stale")):
            with self.subTest(field=key), self.assertRaises(ValueError):
                read(dict(doc, takes=[dict(doc["takes"][0], **{key: value})]))
        with (self.root / doc["takes"][0]["file"]).open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"\x7e")
        with self.assertRaisesRegex(ValueError, "changed"):
            read(doc)

    def test_index_and_symlinks_are_confined_to_the_preview_folder(self):
        plan, doc = self.fixture()
        doc["preview"]["focus"] = "suggested"
        folder = self.root / "batch"
        part = folder / "suggested"
        part.mkdir(parents=True)
        row = dict(focus="suggested", session="suggested/session.json", frames=doc["frames"], start_frame=0)
        index = dict(mode="preview", engine=consistency.ENGINE, passages=[row])
        (folder / "session.json").write_text(json.dumps(index))
        (part / "session.json").write_text(json.dumps(doc))
        name = doc["takes"][0]["file"]
        shutil.copyfile(self.root / name, part / name)

        def run():
            return consistency.matches(folder, "example", doc["frames"], 120., [plan])
        self.assertEqual(run()[0]["path"], (part / name).resolve())
        row["session"] = "../session.json"
        (folder / "session.json").write_text(json.dumps(index))
        with self.assertRaises(ValueError):
            run()
        (part / name).unlink()
        try:
            (part / name).symlink_to(self.root / name)
        except OSError:
            self.skipTest("Symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "outside"):
            consistency.matches(part, "example", doc["frames"], 120., [plan])

    def test_templates_are_local_only_and_escape_titles(self):
        html = self.root / "Review.html"
        review._page(html, '<img src=x> @@DATA@@', {"value": "</script><script>alert(1)</script>"})
        page = html.read_text()
        self.assertEqual(page.count("</script>"), 2)
        self.assertNotIn("<img", page)
        self.assertIn("default-src 'none'", page)
        for banned in ("https:", "http:", "fetch(", "XMLHttpRequest", "localStorage", "eval("):
            self.assertNotIn(banned, page)
        for name in ("Studio", "Smartphone", "Car", "Small speakers", "Mono", "Low volume"):
            self.assertIn(name, page)
        if shutil.which("node"):
            js = page.rsplit("<script>", 1)[1].split("</script>")[0]
            subprocess.run(["node", "--check"], input=js, text=True, check=True)

    @unittest.skipUnless(shutil.which("node"), "Node needed to verify offline decisions")
    def test_vote_and_tie_break_rules(self):
        code = player.resource("review.js")
        logic = code[code.index("function shuffle"):code.index("let group,order")]
        program = """
const assert=require("node:assert/strict");
const data={minimum:{drums:3,vocals:3},suggested:73};
const items=[84,73,101].map((version,i)=>({version,peak:-1,clips:0,lufs:-15,
  metrics:{drums:{count:5,db:i*.1},vocals:{count:5,db:i*.1}}}));
const groups=[{items}];
""" + logic + """
assert.equal(rank([{pick:items[2]}]).choice.version,101);
assert.equal(rank([{pick:null}]).choice.version,84);
items[0].metrics.vocals.count=2;
assert.equal(rank([]).choice.version,73);
items[2].clips=1;
assert.equal(rank([{pick:items[2]}]).choice.version,73);
assert.deepEqual(shuffle(items).map(t=>t.version).sort(),[101,73,84]);
assert.deepEqual(items.map(t=>t.version),[84,73,101]);
"""
        subprocess.run(["node"], input=program, text=True, check=True)

    @unittest.skipUnless(shutil.which("ffmpeg"), "Needs FFmpeg")
    def test_shootout_and_printed_comparison_end_to_end(self):
        project = self.root / "Project.json"
        with patch.object(preview, "session", wraps=preview.session) as start:
            self.invoke(*self.inputs, "--shootout", "--bpm", "120", "--save-project", project)
            self.assertEqual(start.call_count, 2)
        shoot = self.out / "Test-Shootout"
        report = json.loads((shoot / "session.json").read_text())
        self.assertTrue(report["shootout"])
        clips, = report["passages"]
        self.assertEqual([t["version"] for t in clips["takes"]], [84, 73, 101])
        self.assertEqual(len(list(shoot.glob("*.wav"))), 3)
        args = ["--project", project, "--fidelity", "rap", "--check-preview", shoot]
        plan = json.loads(self.invoke(*args, "--preflight"))
        self.assertEqual(plan["preview_check"][0]["frames"], sf.info(self.mix).frames)
        self.invoke(*args)
        full = self.out / "Test-Full"
        info = json.loads((full / "session.json").read_text())
        row, = info["preview_check"]["comparisons"]
        self.assertEqual(row["version"], 101)
        self.assertEqual(row["full_sha256"], clips["takes"][2]["sha256"])
        self.assertEqual(row["flags"], [])
        self.assertEqual(row["readings"]["loudness"], 0.)
        self.assertEqual((full / "Review" / row["excerpt"]).read_bytes(), (full / row["full"]).read_bytes())
        self.assertIn("Review/Check.html", (full / "Listen.html").read_text())
        page = (full / info["preview_check"]["dashboard"]).read_text(encoding="utf-8")
        data = json.loads(page.split('<script id="data" type="application/json">')[1].split("</script>")[0])
        public = (full / "Review" / "checks.json").read_text(encoding="utf-8")
        self.assertEqual(data["measurements"], public)
        self.assertIn("new Blob([data.measurements]", page)
        self.assertEqual(json.loads(public)["comparisons"][0]["readings"], row["readings"])
        for text in (str(self.mix), self.mix.name, row["full"], "input_sha256", "tempo_override"):
            self.assertNotIn(text, public)
        with patch.object(listening, "_render") as render:
            with self.assertRaises(SystemExit):
                self.invoke(*args, "--bpm", "121")
            render.assert_not_called()
        self.assertEqual(len(list(self.out.glob("Test-Full*"))), 1)
