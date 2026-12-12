"""Vocal Dance individual stem tests using synthetic audio only."""

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deai_master import _engine as dsp


class IndividualStems(unittest.TestCase):
    sr = 48000

    def fixture(self):
        t = np.arange(self.sr) / self.sr
        notes = 0.06 * np.sin(2 * np.pi * 460 * t)
        notes[::6000] += 0.36
        return np.column_stack([notes, -notes * 0.8])

    def test_stem_routing_and_return_budget(self):
        x = self.fixture()
        labels = ["Lead Vocals", "Backing Vocals", "Drums", "Percussion", "Bass", "Guitar",
                  "Keyboard", "Strings", "Synth", "Brass", "Other"]
        names = [f"{i:02d} {label}.wav" for i, label in enumerate(labels)]
        stems = {name: x.copy() for name in names}
        wet, stats = dsp.reamp_individual_stems(x, self.sr, stems, 120, os_factor=4)
        self.assertEqual([s["role"] for s in stats], list(dsp._STEM_RECIPES))
        self.assertTrue(all(s["return_rms_ratio"] <= dsp._STEM_RECIPES[s["role"]][1] + 1e-6 for s in stats))
        self.assertLessEqual(np.linalg.norm(wet - x) / np.linalg.norm(x), 0.060001)
        self.assertGreater(np.linalg.norm(wet - x), 1e-4)
        for data in stems.values():
            np.testing.assert_array_equal(data, x)

    def test_unprocessed_mix_is_preserved(self):
        x = self.fixture()
        zeros = np.zeros_like(x)
        for source, stem in ((x, zeros), (zeros, x)):
            result, stats = dsp.reamp_individual_stems(source, self.sr, {"Lead.wav": stem}, 120)
            np.testing.assert_array_equal(source, result)
            self.assertFalse(stats[0]["active"])

    def test_linked_attack_protection_and_release(self):
        dry = np.zeros((self.sr, 2))
        dry[[0, 8000, 28000, -1], 1] = 0.7
        ix, strength = dsp._stem_attacks(dry, self.sr)
        np.testing.assert_array_equal(ix, [0, 8000, 28000, self.sr - 1])
        effect = np.ones_like(dry)
        dsp._apply_attack_envelope(effect, ix, -15.0 * strength, self.sr)
        np.testing.assert_array_equal(effect[:, 0], effect[:, 1])
        self.assertLess(np.max(effect[ix]), 0.20)
        self.assertEqual(effect[13000, 0], 1.0)
        self.assertGreaterEqual(effect.min(), 0)

    def test_final_peak_correction_uses_timing_map(self):
        ref = self.fixture()
        x = np.roll(ref, 1200, axis=0)
        x[7200] *= 0.70
        before = x.copy()
        dsp._preserve_mix_attacks(x, ref, self.sr, np.arange(len(x)) - 1200, ref)
        self.assertGreater(x[7200, 0], before[7200, 0])
        self.assertLessEqual(x[7200, 0]/before[7200, 0], 10**(0.85/20) + 1e-9)
        np.testing.assert_array_equal(x[6000], before[6000])

    def test_stages_and_invalid_inputs(self):
        x = self.fixture()
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            p = Path(d)
            sf.write(p / "input.wav", x, self.sr)
            stems = p / "stems"
            stems.mkdir()
            sf.write(stems / "2 Drums.wav", x, self.sr)
            sf.write(stems / "4 Guitar.wav", x * 0.4, self.sr)
            def run(**kwargs):
                return dsp.process_track(str(p / "input.wav"), d, mode="full", bpm=120,
                                         oversample=4, varispeed_pct=0, force_python_lufs=True,
                                         section_tonal_matching=True, source_aware_treble=True, **kwargs)
            with self.assertRaises(ValueError):
                run(profile="vocal-dance", transient_protection=True)
            with self.assertRaises(ValueError):
                run(profile="vocal-dance", individual_stems=True)
            with self.assertRaises(ValueError):
                run(profile="rock", stems_dir=str(stems), individual_stems=True)
            renders = []
            for protect in (False, True):
                info = run(profile="vocal-dance", stems_dir=str(stems),
                           individual_stems=True, transient_protection=protect)
                self.assertEqual(info["transient_protection"], protect)
                self.assertEqual(len(info["stem_details"]), 2)
                self.assertEqual(sf.info(info["output_wav"]).subtype, "PCM_24")
                self.assertLessEqual(info["proc_tp_dbtp"], -1.0)
                self.assertFalse(info["any_nan_or_inf"])
                renders.append(info["output_wav"])
            self.assertNotEqual(renders[0], renders[1])
            self.assertFalse(np.array_equal(sf.read(renders[0])[0], sf.read(renders[1])[0]))


if __name__ == "__main__":
    unittest.main()
