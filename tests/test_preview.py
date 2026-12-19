"""Selection, context and timing checks for the smart preview renderer."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from deai_master.comparisons import preview, rap, render
from deai_master.comparisons.common import SR


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.source = Path(folder.name) / "Song.wav"
        cls.stems = Path(folder.name) / "stems"
        cls.stems.mkdir()
        # Constant mix energy, but the vocal and drum stems coincide from 8–32 s.
        cls.tone = np.tile([.25, -.25], (SR, 1))
        for path, active in ((cls.source, range(40)), (cls.stems / "Drums.wav", range(32)),
                             (cls.stems / "Lead Vocal.wav", range(8, 40))):
            with sf.SoundFile(path, "w", SR, 2, subtype="PCM_16") as out:
                for i in range(40):
                    out.write(cls.tone if i in active else np.zeros_like(cls.tone))

    def test_automatic_start_and_context(self):
        clip = preview.select(self.source, self.stems)
        self.assertEqual(clip, dict(total=40*SR, start=8*SR, frames=24*SR,
                                    first=5*SR, read_frames=30*SR))

    def test_manual_block_rounding_and_end_clamps(self):
        with patch.object(preview, "_energy", side_effect=AssertionError("unexpected scan")):
            for seconds, offset, start, first, length in [
                (20, -1, 0, 0, 23), (24, 5.51, 5.52, 2.52, 30),
                (20, 19, 19, 16, 24), (30, 80, 10, 7, 33),
            ]:
                with self.subTest(seconds=seconds, offset=offset):
                    clip = preview.select(self.source, self.stems, seconds, offset)
                    self.assertEqual(clip, dict(total=40*SR, start=round(start*SR),
                                                frames=seconds*SR, first=round(first*SR),
                                                read_frames=length*SR))

    def test_invalid_ranges_and_alignment(self):
        for options in (dict(seconds=25), dict(start=np.nan), dict(start=np.inf)):
            with self.assertRaises(ValueError):
                preview.select(self.source, self.stems, **options)
        clip = preview.select(self.source, self.stems, 30, 5)
        for checks in ([], [(2, .8)], [(0, .01)], [(0, np.nan)]):
            with self.assertRaisesRegex(ValueError, "alignment"):
                preview.session(self.source, self.stems, 120, 84, clip, dict(alignment=checks))
        for change in (dict(total=50*SR), dict(read_frames=50*SR), dict(start=9), dict(first=-1)):
            with self.assertRaisesRegex(ValueError, "range"):
                preview.session(self.source, self.stems, 120, 84, {**clip, **change}, {})

    def test_bounded_reads_and_full_song_tempo(self):
        clip = preview.select(self.source, self.stems, 20, 6)
        rec = dict(alignment=[(0, .9)], bpm=87.5)
        for version, cls, override in ((73, render.Session, 125), (84, render.Session, None),
                                       (101, rap.RapSession, None)):
            with self.subTest(version=version), patch.object(sf, "read", wraps=sf.read) as read, \
                    patch.object(render, "meter", return_value={"lufs": -12.}), \
                    patch.object(rap, "alignment", side_effect=AssertionError("cropped alignment")):
                s = preview.session(self.source, self.stems, override, version, clip, rec)
                self.assertIsInstance(s, cls)
                self.assertEqual(s.bpm, override or rec["bpm"])
                self.assertEqual(len(s.x), 26*SR)
                self.assertEqual(len(s.pos), len(s.x))
                self.assertEqual(s.stem("drums").shape, s.x.shape)
                vocal = s.stem["Lead Vocal.wav"]
                self.assertFalse(vocal[:5*SR].any())
                np.testing.assert_array_equal(vocal[5*SR:6*SR], self.tone)
                self.assertEqual(read.call_count, 3)
                for call in read.call_args_list:
                    self.assertEqual(call.kwargs["start"], 3*SR)
                    self.assertEqual(call.kwargs["frames"], 26*SR)

    def test_short_song_silent_tail_and_quiet_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, stems = Path(tmp) / "mix.wav", Path(tmp) / "stems"
            stems.mkdir()
            data = np.zeros((2*SR, 2))
            sf.write(source, data, SR)
            sf.write(stems / "Lead Vocal.wav", data, SR)
            sf.write(stems / "Drums.wav", np.vstack((data, [0, 0])), SR)
            clip = preview.select(source, stems, 24)
            self.assertEqual(clip, dict(total=2*SR, start=0, frames=2*SR, first=0, read_frames=2*SR))
            with self.assertRaisesRegex(ValueError, "quiet"):
                preview.session(source, stems, 120, 84, clip, dict(alignment=[(0, .8)]))
            sf.write(stems / "Drums.wav", np.vstack((data, [.1, 0])), SR)
            with self.assertRaisesRegex(ValueError, "extra frame"):
                preview.select(source, stems, 20)


if __name__ == "__main__":
    unittest.main()
