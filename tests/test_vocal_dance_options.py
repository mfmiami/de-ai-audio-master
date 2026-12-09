"""Regressions for the two independent Vocal Dance mix-bus controls."""

import hashlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from test_regression import make_synthetic_fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deai_master.cli import engine


class VocalDanceOptionsTests(unittest.TestCase):
    def test_all_four_full_renders(self):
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
                         patch.object(engine, "reference_aware_air", wraps=engine.reference_aware_air) as air:
                        result = engine.process_track(
                            str(source), str(root / "out"), stems_dir=str(stem_dir),
                            profile="auto", mode="full", bpm=120, oversample=4,
                            varispeed_pct=0, force_python_lufs=True,
                            section_tonal_matching=tone, source_aware_treble=treble,
                        )
                    self.assertEqual(result["profile"], "vocal-dance")
                    self.assertEqual((result["section_tonal_matching"], result["source_aware_treble"]), (tone, treble))
                    self.assertEqual((eq.call_count, air.call_count), (int(tone), int(treble)))
                    self.assertLessEqual(result["proc_tp_dbtp"], -1.0)
                    wav = Path(result["output_wav"])
                    info = sf.info(wav)
                    self.assertEqual((info.subtype, info.frames, info.channels), ("PCM_24", len(mix), 2))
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

    def test_section_match_preserves_identity_across_boundaries(self):
        sr = 48000
        rng = np.random.default_rng(78)
        noise = rng.normal(0, 0.05, sr * 18 + 541)
        ref = np.column_stack([noise, -noise])
        np.testing.assert_allclose(engine.section_tonal_lock(ref, ref, sr), ref, atol=1e-12)
        gain = np.where(np.arange(len(ref)) < 9 * sr, 0.86, 1.16)
        processed = ref * gain[:, None]
        matched = engine.section_tonal_lock(processed, ref, sr)
        for second in (2, 15):
            window = slice(second * sr, (second + 1) * sr)
            before = np.linalg.norm(processed[window] - ref[window])
            after = np.linalg.norm(matched[window] - ref[window])
            self.assertLess(after, 0.85 * before)

    def test_treble_response_to_bandwidth_and_silence(self):
        sr = 48000
        t = np.arange(sr) / sr
        donor = 0.12 * np.sin(2 * np.pi * 7200 * t)
        full = donor + 0.06 * np.sin(2 * np.pi * 16200 * t)
        full = np.column_stack([full, -full])
        np.testing.assert_array_equal(engine.reference_aware_air(full, full, sr, 4), full)
        self.assertGreater(engine.source_air_mix(np.column_stack([donor, donor]), sr).mean(), 0.40)
        self.assertEqual(engine.source_air_mix(np.zeros_like(full), sr).max(), 0.0)


if __name__ == "__main__":
    unittest.main()
