"""Input selection and failed-write handling for Vocal Dance comparisons."""
from contextlib import contextmanager, redirect_stdout
import errno
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from experiments.v290.__main__ import _print_comparison
from experiments.v290.render import SR, Stems, _write_pair, dsp, output_paths, studio


class ComparisonIOTests(unittest.TestCase):
    def test_pair_shows_counts_and_errors_in_fixed_order_with_missing_measurements(self):
        stream = io.StringIO()
        row = dict(hits=0, drum90=None, active_hits_25ms=5, rms25_p90=.4567,
                   crest25_p90=.23, tone=.0149)
        with redirect_stdout(stream):
            _print_comparison({73: row})
            _print_comparison({70: row, 84: row})
            self.assertEqual(stream.getvalue(), "")
            _print_comparison({84: dict(row, rms25_p90=0., tone=None), 73: row})
        lines = stream.getvalue().splitlines()
        self.assertEqual(lines[2].split(), ["73", "0", "n/a", "5", "0.457", "0.230", "0.015"])
        self.assertEqual(lines[3].split(), ["84", "0", "n/a", "5", "0.000", "0.230", "n/a"])

    def test_dry_mix_uses_validated_stems_and_drum_role(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "Stems [Live]"
            folder.mkdir()
            mix = np.zeros((960, 2))
            sf.write(folder / "Kick.WAV", mix + .25, SR)
            sf.write(folder / "Lead Vox.wav", mix + .125, SR)
            (folder / "._Kick.wav").write_bytes(b"resource fork")
            stems = Stems(folder, len(mix))
            # Additional files after discovery must not change the dry stem list.
            (folder / "other.wav").touch()
            with (patch.object(dsp, "build_linear_phase_comb_fir"),
                  patch.object(dsp, "reamp_individual_stems", return_value=(mix, [])) as reamp,
                  patch.object(dsp, "apply_full_mix_cleanup_vocal_dance") as cleanup,
                  patch.object(dsp, "_room_match")):
                studio.dry_mix(mix, stems, 128, -16.)
            selected = reamp.call_args.args[2]
            self.assertIs(reamp.call_args.args[0], mix)
            self.assertEqual(set(selected), {"Kick.WAV", "Lead Vox.wav"})
            self.assertIs(cleanup.call_args.kwargs["attack_source"], selected["Kick.WAV"])

    def test_reamp_reads_one_validated_stem_at_a_time(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            mix = np.ones((960, 2)) * .1
            for name in ("Synth.wav", "Lead Vox.wav", "Drums.wav"):
                sf.write(folder / name, mix, SR)
            stems = Stems(folder, len(mix))
            events = []
            read = stems._read

            def observe(path):
                events.append(("read", path.name))
                return read(path)

            def process(audio, role, *args):
                events.append(("process", role))
                return audio.copy()

            stems._read = observe
            with patch.object(dsp, "_individual_wet", side_effect=process):
                dsp.reamp_individual_stems(mix, SR, stems, 128)
            self.assertEqual(events, [
                ("read", "Drums.wav"), ("process", "drums"),
                ("read", "Lead Vox.wav"), ("process", "lead"),
                ("read", "Synth.wav"), ("process", "synth")])
            with self.assertRaises(KeyError):
                _ = stems["../outside.wav"]

    def test_rejects_source_and_nonfinite_stems(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            samples = np.zeros((960, 2))
            drums = folder / "Drums.wav"
            sf.write(drums, samples, SR)
            samples[25, 1] = np.nan
            sf.write(folder / "Lead Vox.wav", samples, SR, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "source mix"):
                Stems(folder, len(samples), source=drums)
            stems = Stems(folder, len(samples))
            with self.assertRaisesRegex(ValueError, "finite"):
                stems("lead")
            with self.assertRaisesRegex(ValueError, "finite"):
                dict(stems.items())

    def test_rollback_preserves_existing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            wav, report = output_paths(directory, 19)
            report.write_text("existing")
            with self.assertRaises(FileExistsError):
                _write_pair(wav, report, b"data", "{}")
            self.assertFalse(wav.exists())
            self.assertEqual(report.read_text(), "existing")

    def test_failed_close_rolls_back_pair_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            wav, report = output_paths(directory, 19)
            original_open = Path.open

            @contextmanager
            def fail_on_close(path, *args, **kwargs):
                with original_open(path, *args, **kwargs) as f:
                    yield f
                if path == failing:
                    raise OSError(errno.ENOSPC, "No space left on device")

            for failing in (wav, report):
                with self.subTest(failing=failing.name), patch.object(Path, "open", fail_on_close):
                    with self.assertRaises(OSError) as failure:
                        _write_pair(wav, report, b"data", "{}")
                    self.assertEqual(failure.exception.errno, errno.ENOSPC)
                    self.assertFalse(wav.exists())
                    self.assertFalse(report.exists())
            _write_pair(wav, report, b"data", "{}")
            self.assertEqual(wav.read_bytes(), b"data")
            self.assertEqual(report.read_text(), "{}")
