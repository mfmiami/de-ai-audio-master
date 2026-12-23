"""Beta stem splitter contract. Unit tests never fetch model files."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from deai_master import cli
from deai_master.comparisons import common, preview, render, splitter


class SplitterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "Vocals.wav"
        self.audio = np.random.default_rng(33).uniform(-.2, .2, (96001, 2))
        sf.write(self.src, self.audio, 48000, subtype="PCM_24")

    def run_model(self, cmd, **kwargs):
        # Stand in for the subprocess, including its flat File output.
        _, _, source, output, mode, cache, policy = cmd
        self.assertEqual(policy, "offline")
        self.assertEqual(mode, "speedy")
        self.assertEqual(Path(source), self.src.resolve())
        work = Path(output)
        for name in (*splitter._FULL, "Other Clean.wav"):
            sf.write(work / name, self.audio / 4, 48000, subtype="PCM_24")
        stats = dict(scale=1, frames=len(self.audio), isolation={"active": True})
        (work / "split.json").write_text(json.dumps(stats))
        return subprocess.CompletedProcess(cmd, 0)

    def test_selection_verification_and_repeated_runs(self):
        before = self.src.read_bytes()
        paths = []
        with patch.object(splitter, "_node", return_value="node"), \
                patch.object(subprocess, "run", side_effect=self.run_model):
            for choice in ("clean", "full"):
                result = splitter.split(self.src, self.root, mode="quick", other=choice, offline=True)
                stems = Path(result["stems_dir"])
                paths.append(stems)
                self.assertTrue(Path(result["report_path"]).is_file())
                self.assertLess(result["full_sum_peak_error"], 8 / 2**23)
                self.assertEqual(len(list(stems.rglob("*.wav"))), 4)
                self.assertEqual((stems / "Other Clean.wav").exists(), choice == "clean")
                self.assertEqual((stems.parent / "alternate" / "Other.wav").exists(), choice == "clean")
                self.assertEqual(len(render.Stems(stems, 96001, self.src)), 4)
        self.assertNotEqual(*paths)
        self.assertTrue(all(p.is_dir() for p in paths))
        self.assertEqual(before, self.src.read_bytes())

    def test_reject_damaged_set_before_publication(self):
        def damage(cmd, **kwargs):
            result = self.run_model(cmd)
            sf.write(Path(cmd[3]) / "Bass.wav", self.audio, 48000, subtype="PCM_24")
            return result
        with patch.object(splitter, "_node", return_value="node"), \
                patch.object(subprocess, "run", side_effect=damage):
            with self.assertRaisesRegex(ValueError, "reconstruction"):
                splitter.split(self.src, self.root, mode="quick", offline=True)
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_broken_inputs_rejected_before_node(self):
        with patch.object(splitter, "_node", side_effect=AssertionError("Unexpected node")):
            for rate, samples in ((44100, self.audio), (48000, self.audio[:, 0]), (48000, self.audio[:95999])):
                sf.write(self.src, samples, rate)
                with self.assertRaisesRegex(ValueError, "48 kHz"):
                    splitter.split(self.src, self.root)

    def test_source_mix_and_stems_are_mutually_exclusive(self):
        for flags in (["--stems-dir", str(self.root), "--split-stems"], ["--split-only", "--mode", "full"],
                      ["--split-other", "full"], ["--split-only", "--recommend-only"]):
            with patch.object(sys, "argv", ["deai-master", "--input", str(self.src), *flags]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                cli.main()
            self.assertEqual(err.exception.code, 2)

    def test_short_windows_include_final_samples(self):
        for hop in (48, 240, 960):
            for size in (1, 120, 137, 159, 160, 239, 240, 959, 960):
                a = self.audio[:2*hop+size]
                expected = np.array([(a[i:i+hop]**2).mean() for i in range(0, len(a), hop)])
                np.testing.assert_allclose(common.window_mean(a, hop, power=True), expected)
                self.assertEqual(len(common.window_centers(np.arange(len(a)), hop)), len(expected))

    def test_preview_can_end_on_last_frame(self):
        stems = self.root / "parts"
        stems.mkdir()
        n = 21*48000 + 137
        x = np.full((n, 2), .1)
        for p in (self.src, stems / "Drums.wav", stems / "Lead Vocal.wav"):
            sf.write(p, x, 48000)
        clip = preview.select(self.src, stems, seconds=20, start=30)
        self.assertEqual(clip["start"] + clip["frames"], n)
        with patch.object(render, "meter", return_value={"lufs": -15}):
            session = preview.session(self.src, stems, 120, 84, clip, {"alignment": [(0, 1)]})
            self.assertEqual(len(session.x), n)
        sf.write(stems / "Drums.wav", x[:-1], 48000)
        with self.assertRaisesRegex(ValueError, "length"):
            preview.select(self.src, stems)
