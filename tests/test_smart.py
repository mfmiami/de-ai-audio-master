"""Synthetic preflight, routing, and tempo checks for smart preset selection."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from deai_master import cli
from deai_master.comparisons import mastering, rap, smart
from test_regression import make_synthetic_fixture


def pulse(bpm, strength=.2, agreeing=4):
    return dict(bpm=bpm, strength=strength, agreeing=agreeing, sections=5)


class TempoTests(unittest.TestCase):
    def test_preset_routes(self):
        for values, expected in [
            ((125, 200, 24, -9, -7), 84),
            ((165, 20, 48, -5, -8), 73),
            ((183, 120, 86, -2, -5), 101),
            ((135, 135, 77, None, -9), 84),
            ((12, 150, 60, -5, -30), 73),
            ((4, 10, 0, None, -44), 84),
        ]:
            with self.subTest(values=values):
                self.assertEqual(smart.choose_preset(*values)[0], expected)

    def test_keep_verified_kick(self):
        pulses = dict(mix=pulse(138.2), drums=pulse(138.1))
        self.assertEqual(smart._resolve(138, pulses)[:3], (138, None, "Consistent"))

    def test_unconfirmed_or_unstable_input_retains_fallback(self):
        for part in [None, pulse(140), pulse(90, .01), pulse(150, agreeing=1)]:
            bpm, _, label, _ = smart._resolve(103, dict(mix=part, keys=None))
            self.assertEqual((bpm, label), (103, "Check tempo"))

    def test_kick_subdivision(self):
        pulses = dict(drums=pulse(140), mix=pulse(140.2), synth=pulse(140.1))
        self.assertEqual(smart._resolve(105, pulses)[:3], (140.1, 105, "Reconciled"))

    def test_half_time(self):
        pulses = dict(drums=pulse(73), mix=pulse(146.2, .05))
        self.assertEqual(smart._resolve(91.2, pulses)[:3], (146, 73, "Half-time"))
        self.assertEqual(smart._resolve(73, pulses)[:3], (73, 146, "Half-time"))

    def test_pulse_at_known_tempos_and_inverted_right_channel(self):
        sr = smart.SR
        sound = np.random.default_rng(6).uniform(-.3, .3, size=960)
        for tempo in [92, 120, 137, 156]:
            x = np.zeros((16*sr, 2))
            for idx in np.arange(0, len(x)-len(sound), 60*sr/tempo).astype(int):
                x[idx:idx+len(sound), 0] = sound
            x[:, 1] = -x[:, 0]
            with self.subTest(tempo=tempo):
                result = smart._pulse(x, upper=True)
                self.assertAlmostEqual(result['bpm'], tempo, delta=.5)
        self.assertIsNone(smart._pulse(x[:sr]))
        self.assertIsNone(smart._pulse(np.zeros_like(x)))


class PreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mix = Path(tmp.name)/'mix.wav'
        self.stems = Path(tmp.name)/'stems'
        self.out = Path(tmp.name)/'out'
        self.stems.mkdir()
        mix, self.parts, self.sr = make_synthetic_fixture('hiphop', dur_s=3.6)
        sf.write(self.mix, mix, self.sr, subtype="PCM_24")
        for name, audio in self.parts.items():
            sf.write(self.stems/name, audio, self.sr, subtype="PCM_24")

    def render(self, **kw):
        with redirect_stdout(io.StringIO()):
            return cli.process_track(self.mix, self.out, mode="full",
                                     stems_dir=self.stems, **kw)

    def test_recommendation_requires_explicit_detail_opt_in(self):
        suggestion = dict(version=84, preset="Drum Match", bpm=120,
                          reason="Test", tempo_note="Test",
                          detail=dict(mode="vocal-air", reason="Lead present"))
        for flags, mode in (([], "off"), (["--detail", "off"], "off"),
                            (["--detail", "adaptive"], "vocal-air"),
                            (["--detail", "natural-highs"], "natural-highs")):
            args = ["deai-master", "--input", str(self.mix), "--stems-dir", str(self.stems),
                    "--fidelity", "smart", "--mode", "full", "--out-dir", str(self.out), *flags]
            with self.subTest(flags=flags), patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), \
                    patch.object(smart, "recommend", return_value=suggestion), \
                    patch.object(mastering, "_full", return_value={}) as export:
                cli.main()
                session = export.call_args.args[0]
                self.assertEqual(getattr(session, "detail", {}).get("mode", "off"), mode)

    def test_scan_writes_nothing(self):
        args = ["deai-master", "--input", str(self.mix), "--stems-dir",
                str(self.stems), "--recommend-only", "--out-dir", str(self.out)]
        buf = io.StringIO()
        with patch.object(sys, "argv", args), redirect_stdout(buf):
            cli.main()
        info = json.loads(buf.getvalue())
        self.assertEqual(info['version'], 84)
        self.assertEqual(info['tempo_status'], "Check tempo")
        self.assertEqual([lag for lag, _ in info['alignment']], [0]*6)
        self.assertFalse(self.out.exists())

    def test_single_silent_trailing_frame_only(self):
        name = next(iter(self.parts))
        for value in [0., .25]:
            audio = np.vstack([self.parts[name], [value, 0.]])
            sf.write(self.stems/name, audio, self.sr, subtype='PCM_24')
            if not value:
                self.assertEqual(smart.recommend(self.mix, self.stems)['silent_tail_frames'], 1)
            else:
                with self.assertRaisesRegex(ValueError, 'Non-silent extra'):
                    smart.recommend(self.mix, self.stems)

    def test_wrong_take_rejected(self):
        for name, audio in self.parts.items():
            sf.write(self.stems/name, np.roll(audio, 480, axis=0), self.sr, subtype='PCM_24')
        with self.assertRaisesRegex(ValueError, "line up"):
            smart.recommend(self.mix, self.stems)

    def test_smart_requires_auto_profile(self):
        with self.assertRaisesRegex(ValueError, "auto profile"):
            self.render(fidelity='smart', profile='rock')

    def test_manual_bpm_preserved_on_smart_routing(self):
        answer = dict(version=101, preset="Rap Focus", bpm=146, reason="Test", tempo_note="Test")
        with patch.object(smart, 'recommend', return_value=answer), \
             patch.object(rap, 'master', return_value={}) as render:
            self.render(fidelity='smart', profile='auto', bpm=73)
            self.assertEqual(render.call_args.kwargs['bpm'], 73)
            self.assertEqual(render.call_args.kwargs['recommendation']['bpm'], 146)

    def test_explicit_preset_and_tempo_skip_scan(self):
        with patch.object(smart, "recommend", side_effect=AssertionError("unexpected scan")), \
             patch.object(mastering, "_full", return_value={}) as render:
            self.render(fidelity='73', profile='auto', bpm=110)
            self.assertEqual(render.call_args.args[1], 73)
            self.assertEqual(render.call_args.args[0].bpm, 110)
