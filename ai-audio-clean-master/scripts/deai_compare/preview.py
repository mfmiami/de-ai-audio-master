"""Smart Preview uses a full-song preflight and only renders the requested window."""
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from . import rap, render
from .common import SR

LENGTHS = (20, 24, 30)
_BLOCK = SR // 50
_CONTEXT = 3 * SR


def _total(source):
    info = sf.info(source)
    if (info.samplerate != SR or info.channels != 2 or info.frames < 2 * SR):
        raise ValueError("Preview requires 48 kHz stereo, at least 2 s")
    return info.frames


def _energy(path, total):
    """Match browser scoring while reading at most eight half-second bins at a time."""
    width = SR // 2
    power = np.empty(total // width)
    with sf.SoundFile(path) as src:
        for i in range(0, len(power), 8):
            count = min(8, len(power) - i)
            samples = src.read(count * width, always_2d=True).reshape(count, 2 * width)
            power[i:i + count] = np.einsum("ij,ij->i", samples, samples) / samples.shape[1]
    if not np.isfinite(power).all():
        raise ValueError(f"Non-finite audio in {Path(path).name}")
    reference = max(1e-10, np.percentile(power, 90))
    return np.clip(1 + 10 * np.log10((power + 1e-13) / reference) / 28, 0, 1)


def _suggest(source, tracks, total, seconds):
    count = seconds * 2
    if total // (SR // 2) <= count:
        return 0
    music = _energy(source, total)
    lead = _energy(tracks.require("lead"), total)
    drums = _energy(tracks.require("drums"), total)
    strength = music * (.30 + .34 * lead + .21 * drums + .15 * np.minimum(lead, drums))
    score = np.correlate(strength, np.ones(count) / count, "valid")
    # Leave a little room for context when several passages are equally active.
    edge = np.minimum(np.arange(len(score)), np.arange(len(score))[::-1])
    score *= .95 + .05 * np.minimum(1, edge / 6.)
    return int(np.argmax(score)) * (SR // 2)


FOCUSES = ("vocals", "energy", "dynamics")


def _focus_points(music, lead, drums, width):
    """Rank the same half-second activity windows as the browser."""
    count = len(music)
    if count < width + 8 or len(lead) != count or len(drums) != count:
        return {}
    candidates = []
    for at in range(count - width + 1):
        v = energy = body = loud = active = 0
        quiet = 1.
        for i in range(at, at + width):
            m, l, d = music[i], lead[i], drums[i]
            active += int(m > .12)
            v += l * (1 - .55 * d) * min(1, m * 2)
            energy += m * (.36 + .50 * d + .14 * l)
            body += m
            if i >= at + 3:
                level = (m + music[i-1] + music[i-2] + music[i-3]) / 4
                if level > .12:
                    quiet = min(quiet, level)
                loud = max(loud, level)
        if active < width * .6:
            continue
        edge = .96 + .04 * min(1, at / 6, (count - width - at) / 6)
        candidates.append((at, dict(vocals=v / width * edge, energy=energy / width * edge,
                                     dynamics=(loud - quiet) * math.sqrt(body / width) * edge)))
    picks = {}
    for kind in FOCUSES:
        best = max((scores[kind] for _, scores in candidates), default=0)
        if best < (.045 if kind == "dynamics" else .05):
            continue
        score, choice = -math.inf, None
        for at, scores in candidates:
            distance = min([width] + [abs(at - p) for p in picks.values()])
            if distance < 4 or scores[kind] < best * .6:
                continue
            rank = scores[kind] / best - .35 * (1 - distance / width) + (.42 if distance == width else 0)
            if rank > score:
                score, choice = rank, at
        if choice is not None:
            picks[kind] = choice
    return picks


def selections(source, stems, seconds=24, start=None, focus=None):
    if not focus or focus == "suggested":
        return [select(source, stems, seconds, start)]
    if focus not in (*FOCUSES, "all") or seconds not in LENGTHS or start is not None:
        raise ValueError("Choose one preview focus or a manual start, with 20, 24 or 30 seconds.")
    n = _total(source)
    tracks = render.Stems(stems, n, source)
    picks = _focus_points(_energy(source, n), _energy(tracks.require("lead"), n),
                          _energy(tracks.require("drums"), n), seconds * 2)
    spans = [dict(_span(n, at * (SR // 2), seconds * SR), focus=kind)
             for kind, at in picks.items() if focus in (kind, "all")]
    if not spans:
        # Don't label the default selection as a confidently identified focus.
        spans = [dict(select(source, stems, seconds), focus="suggested", fallback_for=focus)]
    return spans


def _span(total, start, frames):
    start = max(0, min(start, total - frames))
    first = max(0, start - _CONTEXT)
    stop = min(total, start + frames + _CONTEXT)
    return dict(start=start, frames=frames, first=first, read_frames=stop - first, total=total)


def select(source, stems, seconds=24, start=None):
    """Return selection and padded read bounds in frames. Manual starts are in seconds."""
    if seconds not in LENGTHS:
        raise ValueError("Choose a preview length of 20, 24 or 30 seconds")
    total = _total(source)
    tracks = render.Stems(stems, total, source)
    if start is None:
        at = _suggest(source, tracks, total, int(seconds))
    else:
        blocks = float(start) * SR / _BLOCK
        if not math.isfinite(blocks) or abs(blocks) > (2**53 - 1) // _BLOCK:
            raise ValueError("Choose a finite preview start in seconds")
        # Like Math.round in the app, ties advance to the next 20 ms block.
        at = math.floor(blocks + .5) * _BLOCK
    return _span(total, at, min(total, int(seconds) * SR))


def _read(path, first, frames):
    audio, rate = sf.read(path, start=first, frames=frames, always_2d=True)
    if rate != SR or audio.shape != (frames, 2) or not np.isfinite(audio).all():
        raise ValueError(f"Expected a finite 48 kHz stereo passage in {Path(path).name}")
    return audio


class _PassageStems(render.Stems):
    def __init__(self, stems, source, clip):
        super().__init__(stems, clip["total"], source)
        self.first = clip["first"]
        self.frames = clip["read_frames"]

    def _read(self, file):
        return _read(file, self.first, self.frames)


class _Passage:
    """Use the preflight from the full song, including for sparse or quiet excerpts."""

    def __init__(self, source, stems, bpm, clip, recommendation):
        self.source = Path(source)
        self.checks = (recommendation or {}).get("alignment")
        if not self.checks or not all(abs(lag) <= 1 and .2 <= corr <= 1
                                      for lag, corr in self.checks):
            raise ValueError("Run the full-song alignment check before previewing")
        self.recommendation = recommendation
        self.stem = _PassageStems(stems, source, clip)
        self.x = _read(source, clip["first"], clip["read_frames"])
        offset = clip["start"] - clip["first"]
        if np.max(np.abs(self.x[offset:offset + clip["frames"]])) < .0001:
            raise ValueError("This passage is too quiet. Choose a section with music.")
        self._setup(recommendation["bpm"] if bpm is None else bpm)


class _DancePreview(_Passage, render.Session):
    pass


class _RapPreview(_Passage, rap.RapSession):
    pass


def session(source, stems, bpm, version, clip, recommendation):
    """Use checked_render on the returned session, then crop the context before export."""
    if version not in (73, 84, rap.VERSION):
        raise ValueError("Choose Drum Match, Clean Blend or Rap Focus for Smart Preview")
    total = _total(source)
    frames, start = clip["frames"], clip["start"]
    if (frames not in {min(total, s * SR) for s in LENGTHS}
            or (start % _BLOCK and start + frames != total)
            or clip != _span(total, start, frames)):
        raise ValueError("Invalid preview range. Recheck the original mix and stems.")
    cls = _RapPreview if version == rap.VERSION else _DancePreview
    return cls(source, stems, bpm, clip, recommendation)
