"""Bind previews to their inputs and compare actual prints on the unwarped timeline."""
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
import soundfile as sf

from . import dsp, metrics, preview, quality, render
from .common import SR, meter
from .projects import _digest

ENGINE = "2.17.0"
LIMITS = {"loudness": .5, "drums": 1., "vocals": 1., "width": 1.5}
MINIMUM = {"drums": 3, "vocals": 3, "width": 6, "tone": 6}
_FOCUSES = (*preview.FOCUSES, "suggested", "selection")


def fingerprint(source, stems):
    """Hash the actual aligned samples in order, including the effective stem roles.

    Float WAV headers can contain a fresh timestamp on each import. Decoded audio
    keeps this stable for converted WAVs, ZIPs, timing corrections and moved files.
    """
    total = sf.info(source).frames
    tracks = render.Stems(stems, total, source)
    h = hashlib.sha256(f"deai-pcm-1/{SR}/{total}".encode())
    for path in (Path(source), *tracks.files):
        role = "mix" if path == Path(source) else dsp.individual_stem_role(path.name)
        h.update(json.dumps([role, None if role == "mix" else path.name]).encode())
        with sf.SoundFile(path) as wav:
            for block in wav.blocks(blocksize=SR * 4, frames=total, dtype="float64"):
                h.update(block.astype("<f8", copy=False).tobytes())
    return h.hexdigest()


def stamp(item, take):
    """Detect stale associations between a print and its timeline or recipe."""
    fields = [item["input_sha256"], item["source_frames"], item["start_frame"], item["frames"],
              float(item["bpm"]), take["version"], take["detail"]["mode"], take["sha256"]]
    return hashlib.sha256(json.dumps(fields, allow_nan=False).encode()).hexdigest()


def _json(path):
    if not path.is_file() or path.suffix.lower() != ".json":
        raise ValueError("Choose a preview folder or session.json.")
    with path.open("rb") as src:
        raw = src.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("Preview session is too large.")
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Cannot read this preview session.") from exc
    if not isinstance(doc, dict) or doc.get("mode") != "preview" or doc.get("engine") != ENGINE:
        raise ValueError(f"Choose a DeAI Audio CLI v{ENGINE} preview or shootout session.")
    return doc


def _inside(folder, name):
    candidate = (folder / name).resolve()
    if not candidate.is_relative_to(folder):
        raise ValueError("A preview file points outside its session.")
    return candidate


def _passages(folder, doc):
    if "passages" not in doc:
        yield folder, doc
        return
    rows = doc["passages"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 3:
        raise ValueError("Expected one to three preview passages.")
    for row in rows:
        if doc.get("shootout") is True:
            yield folder, row
        else:
            focus = row["focus"]
            if focus not in _FOCUSES or row["session"] != f"{focus}/session.json":
                raise ValueError("Invalid preview index.")
            child = _inside(folder, row["session"])
            passage = _json(child)
            if (passage["preview"]["focus"] != focus or
                    any(row[k] != passage[k] for k in ("start_frame", "frames"))):
                raise ValueError("The preview index and passage disagree.")
            yield child.parent, passage


def _verify(folder, passage, take):
    name = take["file"]
    if (not isinstance(name, str) or len(name) > 180 or
            not re.fullmatch(r"[\w .·-]+-Preview\.wav", name)):
        raise ValueError("Invalid preview WAV filename.")
    path = _inside(folder, name)
    frames = passage["frames"]
    if (take["frames"] != frames or not path.is_file() or path.stat().st_size != 44 + 6 * frames
            or take["sha256"] != _digest(path) or take["preview_id"] != stamp(passage, take)):
        raise ValueError("A preview WAV or its settings changed. Recreate the preview.")
    info = sf.info(path)
    if (info.format, info.subtype, info.samplerate, info.channels, info.frames) != (
            "WAV", "PCM_24", SR, 2, frames):
        raise ValueError("Expected an unmodified stereo 24-bit preview.")
    return path


def matches(location, identity, total, bpm, plans):
    """Validate every requested comparison before starting an expensive full render."""
    path = Path(location).resolve()
    if path.is_dir():
        path = _inside(path, "session.json")
    doc = _json(path)
    result = []
    seen = set()
    try:
        for folder, passage in _passages(path.parent, doc):
            if passage.get("input_sha256") != identity or passage["source_frames"] != total:
                raise ValueError("Preview inputs differ. Use the same mix, stems, roles and timing.")
            if passage["bpm"] != bpm:
                raise ValueError("Preview tempo differs. Use the same --bpm as the preview.")
            if (passage["mode"] != "preview" or passage["engine"] != ENGINE or
                    passage["varispeed_pct"] != 0 or passage["sample_rate"] != SR or passage["bit_depth"] != 24):
                raise ValueError("Incompatible preview format.")
            at, n = passage["start_frame"], passage["frames"]
            clip = passage["preview"]
            focus = clip.get("focus", "selection")
            if (type(at) is not int or type(n) is not int or at < 0 or at + n > total or
                    n not in {min(total, s * SR) for s in preview.LENGTHS} or
                    (at % (SR // 50) and at + n != total) or focus not in _FOCUSES or
                    any(clip[k] != v for k, v in preview._span(total, at, n).items()) or (at, n) in seen):
                raise ValueError("Invalid or repeated preview range.")
            seen.add((at, n))
            for i, plan in enumerate(plans):
                takes = [t for t in passage["takes"] if t["version"] == plan["version"] and
                         t["detail"]["mode"] == plan["detail"]["mode"]]
                if len(takes) != 1:
                    raise ValueError(f"No unique preview for {plan['name']}. Match the preset and detail setting.")
                file = _verify(folder, passage, takes[0])
                result.append(dict(index=i, focus=focus, start_frame=at, frames=n, path=file,
                                   sha256=takes[0]["sha256"], preview_id=takes[0]["preview_id"]))
    except (KeyError, TypeError, AttributeError, OverflowError, IndexError) as exc:
        raise ValueError("Incomplete or invalid preview session.") from exc
    return sorted(result, key=lambda row: (row["index"], row["start_frame"]))


def summarize(a, b, analysis):
    """Mirror the web review thresholds. A missing reading never counts as zero."""
    readings = dict(loudness=round(b - a, 6))
    for kind in ("drums", "vocals", "width"):
        m = analysis["metrics"][kind]
        readings[kind] = m["db"] if m["count"] >= MINIMUM[kind] else None
    flags = [k for k, v in readings.items() if v is not None and abs(v) >= LIMITS[k] - 1.e-8]
    limited = [k for k, v in readings.items() if v is None]
    return dict(readings=readings, flags=flags, limited=limited)


def _compare(p, f, stems, at):
    a, b = meter(p)["lufs"], meter(f)["lufs"]
    lower = min(a, b)
    def part(role):
        return preview._read(stems.require(role), at, len(p))
    attacks, _ = dsp._stem_attacks(part("drums"), SR)
    entries = metrics._lead_events(part("lead"))
    q = quality.measure(p * 10 ** ((lower - a) / 20), f * 10 ** ((lower - b) / 20),
                        np.arange(len(p)), attacks, entries)
    summary = summarize(a, b, q)
    cues = [dict(h, song_seconds=at / SR + h["time"]) for h in q["highlights"]
            if h["kind"] in summary["flags"]]
    return dict(preview_lufs=a, final_lufs=b, quality=q, cues=cues, **summary)


def _display(row):
    labels = {"drums": "Drum impact", "vocals": "Vocal detail", "width": "Stereo width"}
    print(f"Preview check · {row['name']} · {row['start_frame'] / SR:g} s · "
          f"Level {row['readings']['loudness']:+.3f} LU")
    for kind, label in labels.items():
        reading = row["readings"][kind]
        value = "insufficient signal" if reading is None else f"{reading:.4f} dB"
        print(f"  {label} · {value}")
    if "loudness" in row["flags"]:
        print("  Review loudness with level matching off.")
    for cue in row["cues"]:
        print(f"  Review {labels[cue['kind']].lower()} at {cue['song_seconds']:.2f} s "
              f"({cue['db']:+.2f} dB)")


def check(stage, source, stems, takes, comparisons):
    """Only reference the original print. The new listening folder contains short copies."""
    folder = stage / "Review"
    folder.mkdir()
    tracks = render.Stems(stems, sf.info(source).frames, source)
    rows = []
    for n, item in enumerate(comparisons, 1):
        at, count = item["start_frame"], item["frames"]
        take = takes[item["index"]]
        old, new = f"{n}-Preview.wav", f"{n}-Full-excerpt.wav"
        shutil.copyfile(item["path"], folder / old)
        if _digest(folder / old) != item["sha256"]:
            raise ValueError("Preview changed during rendering. Choose an unchanged preview.")
        p = preview._read(folder / old, 0, count)
        f = preview._read(stage / take["file"], at, count)
        sf.write(folder / new, f, SR, subtype="PCM_24")
        result = _compare(p, f, tracks, at)
        row = dict(name=take["name"], version=take["version"], detail=take["detail"]["mode"],
                   focus=item["focus"], start_frame=at, frames=count, preview_id=item["preview_id"],
                   preview=old, excerpt=new, preview_sha256=item["sha256"], excerpt_sha256=_digest(folder / new),
                   full=take["file"], full_sha256=take["sha256"], **result)
        rows.append(row)
        _display(row)
    return dict(limits=LIMITS, minimum={k: MINIMUM[k] for k in LIMITS if k in MINIMUM},
                comparisons=rows, dashboard="Review/Check.html")
