"""Portability, display ranges and HTML safety for the offline listening page."""
from html import escape
import json
import unittest

from deai_master.comparisons import listen


def make_take():
    metrics = {k: dict(count=0, db=None) for k in ("drums", "vocals", "tone", "width")}
    metrics["tone"] = dict(count=12, db=.4)
    highlights = [dict(time=2.35, kind="tone", db=-.8)]
    quality = dict(metrics=metrics, highlights=highlights)
    return dict(file="A.wav", frames=24 * 48000, name="Drum Match", peaks=[.1, .2, .6],
                metrics=dict(lufs=-15.5, peak8=-1.11, clips=0, quality=quality))


def payload(page):
    script = page.split('<script id="data" type="application/json">')[1]
    return json.loads(script.split("</script>")[0])


class ListenTests(unittest.TestCase):
    def setUp(self):
        self.ref = {"file": "Original.wav", "peaks": [.25, .15, .2]}
        self.a = make_take()

    def test_one_or_two_takes_with_song_relative_clock(self):
        b = dict(make_take(), file="B.wav", name="Clean Blend")
        b["metrics"]["dbtp"] = -1.07
        for takes in ([self.a], [self.a, b]):
            data = payload(listen.page("Demo", self.ref, takes, start_frame=9 * 48000))
            self.assertEqual((data["start"], data["duration"]), (9, 24))
            self.assertEqual(data["tracks"][0]["url"], "./Original.wav")
            self.assertEqual(data["tracks"][0]["peaks"], self.ref["peaks"])
            self.assertEqual(len(data["tracks"]), len(takes) + 1)
            for key, rendered, expected in zip("AB", data["tracks"][1:], takes):
                self.assertEqual(rendered["name"], f"{key} · {expected['name']}")
                self.assertEqual(rendered["quality"], expected["metrics"]["quality"])
                self.assertEqual(rendered["peak"], -1.11 if key == "A" else -1.07)
                self.assertEqual(rendered["peaks"], expected["peaks"])

    def test_protected_comparison_matches_playback_to_quietest_take(self):
        self.ref["metrics"] = dict(lufs=-14.)
        b = dict(make_take(), file="B.wav")
        self.assertNotIn("volume", payload(listen.page("Demo", self.ref, [b]))["tracks"][0])
        self.a["metrics"].update(lufs=-16., headroom=dict(gain_db=-2.))
        tracks = payload(listen.page("Demo", self.ref, [self.a, b]))["tracks"]
        for track in tracks:
            self.assertAlmostEqual(track["volume"], 10 ** ((-16. - track["lufs"]) / 20))
            self.assertLessEqual(track["volume"], 1.)
        self.assertEqual(tracks[1]["gain"], -2.)

    def test_untrusted_names_and_url_characters(self):
        title = '<img src=x onerror="alert(1)"> @@DATA@@'
        name = '</script><script>alert(1)</script> @@TITLE@@'
        a = dict(self.a, name=name, file="Takes/Été? #1%.wav", source="/private/sources.wav")
        page = listen.page(title, self.ref, [a])
        self.assertIn(escape(title), page)
        self.assertNotIn("<img", page)
        self.assertEqual(page.count("</script>"), 2)
        self.assertNotIn("/private", page)
        self.assertIn("default-src 'none'", page)
        self.assertNotIn("http:", page)
        self.assertNotIn("https:", page)
        entry = payload(page)["tracks"][1]
        self.assertEqual(entry["name"], "A · " + name)
        self.assertEqual(entry["url"], "./Takes/%C3%89t%C3%A9%3F%20%231%25.wav")

    def test_reject_external_files_and_invalid_data(self):
        for file in ("../audio.wav", "/source.wav", "https://example.org/a.wav",
                     "other/../song.wav", r"C:\source.wav", "audio.html"):
            with self.subTest(file=file), self.assertRaises(ValueError):
                listen.page("Demo", dict(self.ref, file=file), [self.a])
        for invalid in ([], [self.a] * 3, [self.a, dict(self.a, frames=2)],
                        [dict(self.a, peaks=[float("nan")])]):
            with self.assertRaises(ValueError):
                listen.page("Demo", self.ref, invalid)
