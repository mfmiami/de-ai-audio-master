"""Assemble local pages from small, explicitly selected listening metadata."""
from html import escape
import json

from . import player
from .common import SR
from .consistency import LIMITS, MINIMUM
from .listen import _track


def _media(name, digest, level):
    track = _track(dict(file=name, sha256=digest, peaks=[]))
    del track["peaks"]
    return dict(track, lufs=level)


def _page(file, title, data):
    template = player.embed(player.resource("review.html"))
    before, after = template.replace("@@REVIEW@@", player.resource("review.js")).split("@@DATA@@")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    file.write_text(before.replace("@@TITLE@@", escape(title)) + payload + after, encoding="utf-8")


def shootout(folder, title, report):
    groups = []
    for passage in report["passages"]:
        items = []
        for t in passage["takes"]:
            m = t["metrics"]
            item = _media(t["file"], t["sha256"], m["lufs"])
            cue = t["listening_guide"]["focus"]
            items.append(dict(item, version=t["version"], name=t["name"],
                              peak=max(m["peak8"], m["dbtp"]), clips=m["clips"],
                              metrics=m["quality"]["metrics"], tip=cue["tip"] if cue else None))
        groups.append(dict(items=items, focus=passage["preview"].get("focus", "selection"),
                           start=passage["start_frame"] / SR, duration=passage["frames"] / SR))
    data = dict(shootout=True, groups=groups, bpm=report["bpm"], minimum=MINIMUM,
                suggested=report["passages"][0]["recommendation"]["version"])
    _page(folder / "Listen.html", title, data)


def checks(folder, title, report, bpm):
    groups = []
    for row in report["comparisons"]:
        items = [_media(row["preview"], row["preview_sha256"], row["preview_lufs"]),
                 _media(row["excerpt"], row["excerpt_sha256"], row["final_lufs"])]
        groups.append(dict(items=items, name=row["name"], focus=row["focus"],
                           start=row["start_frame"] / SR, duration=row["frames"] / SR,
                           readings=row["readings"], flags=row["flags"], limited=row["limited"],
                           cues=row["cues"], counts={k: m["count"] for k, m in row["quality"]["metrics"].items()}))
    # A compact report can travel without project paths, filenames or audio.
    measurements = dict(sample_rate=SR, bpm=bpm, limits=LIMITS, minimum=report["minimum"],
                        method="Final minus preview in LU. Other values are matched absolute p90 changes in dB.",
                        comparisons=[{k: v for k, v in g.items() if k != "items"} |
                                     dict(preview_lufs=g["items"][0]["lufs"], final_lufs=g["items"][1]["lufs"])
                                     for g in groups])
    text = json.dumps(measurements, indent=2, allow_nan=False) + "\n"
    (folder / "Review" / "checks.json").write_bytes(text.encode("utf-8"))
    _page(folder / report["dashboard"], title,
          dict(shootout=False, groups=groups, limits=LIMITS, measurements=text))
