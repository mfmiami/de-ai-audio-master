"""Smart Import at the CLI boundary, including failure and cleanup paths."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import soundfile as sf

from deai_master import cli
from deai_master.comparisons import smart_import as imp, wave_import as wav
from deai_master.comparisons import __main__ as comparisons, splitter
from deai_master.comparisons.common import SR


class ImportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "mix.wav"
        self.stems = self.root / "mix Stems"
        self.stems.mkdir()
        self.out = self.root / "results"
        rng = np.random.default_rng(215)
        self.a, self.b = rng.integers(-1000, 1000, size=(2, 3 * SR + 137, 2), dtype=np.int16)
        for part in (self.a, self.b):
            part[:4800] = part[-4800:] = 0
        sf.write(self.source, self.a + self.b, SR)
        self.vocal = self.stems / "Lead Vocal.wav"
        self.drums = self.stems / "Drums.wav"
        sf.write(self.vocal, self.a, SR)
        sf.write(self.drums, self.b, SR)
        self.parts = ["--stems-dir", self.stems]
        self.archive = self.root / "mix Stems.zip"

    def run_cli(self, *args, main=cli.main, error=None):
        out, err = io.StringIO(), io.StringIO()
        argv = ["deai", "--input", self.source, "--out-dir", self.out, *args]
        with patch.object(sys, "argv", list(map(str, argv))), redirect_stdout(out), redirect_stderr(err):
            if error:
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(error, err.getvalue())
            else:
                main()
        return json.loads(out.getvalue()) if out.getvalue() else None

    def test_ready_uses_six_checks_and_leaves_native_sources_alone(self):
        with patch("shutil.which", return_value="/bin/ffmpeg"):
            result = self.run_cli(*self.parts, "--preflight", "--compare-with", "73")
        self.assertTrue(result["ready"])
        self.assertEqual(result["alignment"], [[0, 1.0]] * 6)
        self.assertEqual(result["corrections"], [])
        self.assertFalse(self.out.exists())
        stage, = result["estimate"]["stages"]
        self.assertEqual(stage["stage"], "preview")
        self.assertGreater(stage["working_gb"], 0)
        with patch.object(cli.engine, "process_track") as render:
            self.run_cli(*self.parts, "--mode", "full", "--fidelity", "84")
            self.assertEqual(Path(render.call_args.kwargs["stems_dir"]), self.stems)
            self.assertEqual(Path(render.call_args.kwargs["input_path"]), self.source)

    def test_mixed_rates_keep_duration_and_stereo(self):
        from scipy.signal import resample_poly
        for part, rate, path in [(self.a, 44100, self.vocal), (self.b, 96000, self.drums)]:
            sf.write(path, resample_poly(part / 32768., rate, SR, axis=0), rate, subtype="FLOAT")
        report = self.run_cli(*self.parts, "--preflight", main=comparisons.main)
        self.assertEqual(report["frames"], len(self.a))
        self.assertEqual([s["source_rate"] for s in report["stems"]], [96000, 44100])
        self.assertTrue(all(lag == 0 and score > .9 for lag, score in report["alignment"]))
        self.assertFalse(self.out.exists())

    def test_zip_and_filename_roles_without_permanent_extraction(self):
        with zipfile.ZipFile(self.archive, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(self.vocal, "session/A.wav")
            z.write(self.drums, "session/B.wav")
            z.writestr("__MACOSX/._A.wav", b"metadata")
            z.writestr("notes.txt", b"ignored")
        self.assertEqual(Path(cli.engine.find_matching_stems_dir(str(self.source))), self.stems)
        before = self.archive.read_bytes()
        args = ["--stems-zip", self.archive]
        missing = self.run_cli(*args, "--preflight")
        self.assertFalse(missing["ready"])
        self.assertEqual(len(missing["issues"]), 2)
        args.extend(["--stem-role", "A.wav=lead", "--stem-role", "B.wav=drums"])
        report = self.run_cli(*args, "--estimate")
        self.assertTrue(all(s["assigned"] for s in report["stems"]))
        self.assertTrue(report["archive"])
        with patch.object(cli.engine, "process_track") as render:
            def check(**kw):
                prepared = Path(kw["stems_dir"])
                stems = imp.Stems(prepared, len(self.a), self.source)
                np.testing.assert_array_equal(stems("lead"), self.a / 32768.)
                np.testing.assert_array_equal(stems("drums"), self.b / 32768.)
                self.assertIn("smart_import", imp.annotate({}))
            render.side_effect = check
            self.run_cli(*args)
            self.assertFalse(Path(render.call_args.kwargs["stems_dir"]).exists())
        self.assertEqual(imp.annotate({}), {})
        self.assertEqual(self.archive.read_bytes(), before)
        self.run_cli(*args, "--stem-role", "A.wav=lead", error="repeated")
        self.run_cli(*args, "--stem-role", "missing.wav=bass", error="Invalid")

    def test_all_roles_and_browser_exports(self):
        for role in imp.ROLE_NAMES:
            row, = imp._roles([Path("1.wav")], ["1.wav=" + role])
            self.assertEqual(imp.dsp.individual_stem_role(row["engine_name"]), role)
        names = [Path(f"Drum Solo - {label} - DeAI Audio 24bit.wav")
                 for label in ("Vocals", "Drums", "Bass", "Other Clean", "Other Full")]
        self.assertEqual([r["role"] for r in imp._roles(names[:-1], [])],
                         ["lead", "drums", "bass", "other"])
        with self.assertRaisesRegex(ValueError, "one Other"):
            imp._roles(names, [])

    def test_alignment_requires_opt_in_and_preserves_pcm(self):
        sf.write(self.vocal, np.pad(self.a, ((2400, 0), (0, 0))), SR)
        sf.write(self.drums, np.pad(self.b, ((0, 125), (0, 0))), SR)
        before = self.vocal.read_bytes()
        report = self.run_cli(*self.parts, "--preflight")
        self.assertFalse(report["applied"] or report["ready"])
        self.assertEqual([(c["shift_earlier_frames"], c["end_pad_frames"])
                          for c in report["corrections"]], [(0, -125), (2400, 0)])
        self.run_cli(*self.parts, error="--auto-align")
        self.assertFalse(self.out.exists())

        def verify(**kw):
            folder = Path(kw["stems_dir"])
            self.assertTrue(imp.annotate({})["smart_import"]["applied"])
            for path, expected in [(self.vocal, self.a), (self.drums, self.b)]:
                np.testing.assert_array_equal(sf.read(folder / path.name, dtype="int16")[0], expected)
            raise ValueError("simulated render failure")

        with patch.object(cli.engine, "process_track", side_effect=verify) as render:
            self.run_cli(*self.parts, "--auto-align", error="simulated render failure")
            self.assertFalse(Path(render.call_args.kwargs["stems_dir"]).exists())
        self.assertEqual(self.vocal.read_bytes(), before)
        self.assertEqual(imp.annotate({}), {})

    def test_early_stems_and_short_tail(self):
        for path, part in ((self.vocal, self.a), (self.drums, self.b)):
            sf.write(path, part[500:-37], SR)
        report = self.run_cli(*self.parts, "--preflight")
        self.assertEqual([(c["shift_earlier_frames"], c["end_pad_frames"])
                          for c in report["corrections"]], [(-500, 37)] * 2)
        self.assertEqual(report["alignment"], [[0, 1.0]] * 6)

    def test_rejects_audible_trims_and_wrong_takes(self):
        sf.write(self.vocal, np.vstack([self.a, self.a[6000:6100]]), SR)
        self.run_cli(*self.parts, "--auto-align", error="cut audio")
        sf.write(self.vocal, np.pad(self.a, ((0, 2 * SR + 1), (0, 0))), SR)
        self.run_cli(*self.parts, "--preflight", error="over 2 seconds")
        sf.write(self.vocal, self.a[::-1], SR)
        sf.write(self.drums, self.b[::-1], SR)
        self.run_cli(*self.parts, "--preflight", error="does not line up")
        with self.assertRaisesRegex(ValueError, "manual"):
            wav.correct(self.drums, self.out, SR // 4 + 1, len(self.b))

    def test_offline_preflight_never_starts_a_split(self):
        with patch.object(splitter, "split") as split, patch.object(splitter, "_node", return_value="node"):
            report = self.run_cli("--preflight", "--split-only", "--split-stems", "quick", "--offline")
            split.assert_not_called()
        self.assertFalse(self.out.exists())
        self.assertTrue(report["ready"])
        self.assertEqual([s["stage"] for s in report["estimate"]["stages"]], ["split-quick"])
        self.assertFalse(self.run_cli("--fidelity", "84", "--preflight")["ready"])

    def test_legacy_auto_rate_fallback_and_zip_discovery(self):
        sf.write(self.source, self.a + self.b, 32000)
        with patch.object(cli.engine, "process_track") as render:
            self.run_cli(*self.parts)
            self.assertEqual(Path(render.call_args.kwargs["input_path"]), self.source)
        self.stems.rename(self.root / "moved")
        self.archive.touch()
        self.assertEqual(Path(cli.engine.find_matching_stems_dir(str(self.source))), self.archive)

    def test_classic_preflight_preserves_native_rate(self):
        sf.write(self.source, self.a[:, 0], 44100)
        result = self.run_cli("--preflight", "--fidelity", "classic")
        self.assertEqual((result["sample_rate"], result["frames"]), (44100, len(self.a)))
        self.run_cli("--preflight", "--split-only", error="stereo")

    def test_invalid_samples_and_source_in_stem_folder(self):
        data = self.a / 32768.
        data[789, 1] = np.nan
        sf.write(self.vocal, data, SR, subtype="FLOAT")
        self.run_cli(*self.parts, "--preflight", error="Invalid")
        self.source.rename(self.stems / self.source.name)
        self.source = self.stems / self.source.name
        self.run_cli(*self.parts, "--preflight", error="separate")

    def test_archive_checks(self):
        link = zipfile.ZipInfo("link.wav")
        link.external_attr = stat.S_IFLNK << 16
        for index, names in enumerate([["../a.wav"], ["/a.wav"], [r"C:\a.wav"],
                                       ["con.wav"], ["a.wav", "more/A.WAV"], [link], ["empty.txt"]]):
            with zipfile.ZipFile(self.archive, "w") as z:
                for name in names:
                    z.writestr(name, b"data")
            with self.assertRaises(ValueError):
                wav.unpack(self.archive, self.root / str(index))
        with zipfile.ZipFile(self.archive, "w") as z:
            z.write(self.drums, "drums.wav")
        with patch.object(wav, "MAX_EXPANDED", 64), self.assertRaisesRegex(ValueError, "expanded"):
            wav.unpack(self.archive, self.root / "limit")
        corrupt = bytearray(self.archive.read_bytes())
        corrupt[123] ^= 1
        self.archive.write_bytes(corrupt)
        with self.assertRaisesRegex(ValueError, "damaged"):
            wav.unpack(self.archive, self.root / "corrupt")


class ConverterTests(unittest.TestCase):
    def test_passband_and_chunk_boundary(self):
        with tempfile.TemporaryDirectory() as home:
            for rate in (44100, 96000):
                src, dst = Path(home) / "in.wav", Path(home) / f"{rate}.wav"
                n = 5 * rate + 1137
                frequencies = np.array([997, 20000])
                def probe(length, sr):
                    return .25 * np.sin(2 * np.pi * np.arange(length)[:, None] * frequencies / sr)
                sf.write(src, probe(n, rate), rate, subtype="FLOAT")
                x, sr = sf.read(wav.convert(src, dst, wav.inspect(src)))
                self.assertEqual(sr, SR)
                self.assertEqual(len(x), (n * SR + rate // 2) // rate)
                np.testing.assert_allclose(x[200:-200], probe(len(x), SR)[200:-200], atol=2e-6)

    def test_stopband(self):
        with tempfile.TemporaryDirectory() as home:
            src, dst = Path(home) / "in.wav", Path(home) / "out.wav"
            x = .5 * np.sin(2 * np.pi * 28000 * np.arange(96000) / 96000)
            sf.write(src, np.column_stack((x, x)), 96000, subtype="FLOAT")
            y, _ = sf.read(wav.convert(src, dst, wav.inspect(src)))
            self.assertLess(np.max(np.abs(y[200:-200])), 1e-6)


if __name__ == "__main__":
    unittest.main()
