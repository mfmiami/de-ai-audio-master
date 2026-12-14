"""Exercise the local UI's render endpoint without starting a network server."""

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deai_master import web_ui


class RoomUiTests(unittest.TestCase):
    def submit(self, render, *, has_stems=True, **options):
        job = {"mix": "mix.wav", "stems_dir": "stems", "out_dir": "out", "has_stems": has_stems}
        payload = json.dumps({"job_id": "test", **options}).encode()
        handler = web_ui.Handler.__new__(web_ui.Handler)
        handler.path = "/api/run"
        handler.headers = {"Content-Length": str(len(payload))}
        handler.rfile = io.BytesIO(payload)
        handler._send_json = Mock()
        with patch.dict(web_ui.JOBS, {"test": job}), patch.object(web_ui, "process_track", render):
            handler.do_POST()
        handler._send_json.assert_called_once()
        return handler._send_json.call_args.args

    def test_legacy_request_keeps_profile_defaults(self):
        render = Mock(return_value={"output_wav": "out/mix.wav"})
        self.submit(render, has_stems=False, profile="rock")
        args = render.call_args.kwargs
        self.assertEqual(args["room_preset"], "off")
        self.assertIsNone(args["varispeed_pct"])
        self.assertIsNone(args["stems_dir"])
        self.assertFalse(args["individual_stems"])
        self.assertFalse(args["transient_protection"])

    def test_manual_stem_options_do_not_force_room_or_matching(self):
        render = Mock(return_value={"output_wav": "out/mix.wav"})
        self.submit(render, profile="vocal-dance", individual_stems=True, transient_protection=True)
        args = render.call_args.kwargs
        self.assertTrue(args["individual_stems"])
        self.assertTrue(args["transient_protection"])
        self.assertEqual(args["room_preset"], "off")
        self.assertFalse(args["section_tonal_matching"])
        self.assertFalse(args["source_aware_treble"])
        self.assertIsNone(args["varispeed_pct"])

    def test_room_options_forwarded_in_both_modes(self):
        for mode in ("audition", "full"):
            for name in ("reference", "balanced", "refined"):
                with self.subTest(mode=mode, name=name):
                    options = dict(mode=mode, room_preset=name, varispeed_pct=0, profile="auto",
                                   individual_stems=True, transient_protection=True,
                                   section_tonal_matching=True, source_aware_treble=True)
                    render = Mock(return_value={"output_wav": "out/test.wav", "room_preset": name})
                    result, = self.submit(render, **options)
                    for key, value in options.items():
                        self.assertEqual(render.call_args.kwargs[key], value, key)
                    self.assertEqual(render.call_args.kwargs["stems_dir"], "stems")
                    self.assertEqual(result["result"]["room_preset"], name)
                    self.assertEqual(result["output_name"], "test.wav")

    def test_fidelity_defaults_and_report_download(self):
        for choice in (None, "classic", "73", "84"):
            with self.subTest(choice=choice):
                payload = {} if choice is None else {"fidelity": choice}
                render = Mock(return_value={"output_wav": "out/song.wav",
                                            "report_path": "out/song.json"})
                data, = self.submit(render, mode="full", **payload)
                self.assertEqual(render.call_args.kwargs["fidelity"], choice or "auto")
                self.assertEqual(data["report_name"], "song.json")

    def test_invalid_settings_return_engine_message_as_bad_request(self):
        message = "Room presets require 0% varispeed"
        render = Mock(side_effect=ValueError(message))
        result, status = self.submit(render, room_preset="refined", varispeed_pct=1.25)
        self.assertEqual(status, 400)
        self.assertEqual(result["error"], message)
        self.assertEqual(render.call_args.kwargs["varispeed_pct"], 1.25)


if __name__ == "__main__":
    unittest.main()
