"""Read-only listening cues for a 48 kHz stereo mix and its aligned render.

All levels are measured in the full mixes. The stems supply timestamps only.
The numbers describe changes relative to the source.
"""
from operator import index

import numpy as np
from scipy.fft import rfft

from . import dsp, metrics
from .common import SR as _SR

_EVENT = _SR // 40              # 25 ms
_FRAME = _SR // 20              # 50 ms
_BATCH = 32                     # Cap scratch space independent of track length.
_CUE_DB = 0.05                  # A display threshold, not an audibility claim.


def analyze(x, y, tracks, pos, start=0, stop=None):
    """Use DeAI Audio's stem detectors and measure the displayed portion."""
    drums, _ = dsp._stem_attacks(tracks("drums"), _SR)
    vocals = metrics._lead_events(tracks("lead"))
    return measure(x, y, pos, drums, vocals, start, stop)


def _powers(audio, starts, kind):
    """Return per-observation powers. Only gather a small batch at a time."""
    n = _FRAME if kind == "mix" else _EVENT
    offsets = np.arange(n)
    result = np.empty((len(starts), 4 if kind == "mix" else 1))
    if kind != "drums":
        win = np.hanning(n + 1)[:-1].astype(np.float32)
        # The stereo average cancels the 2x one-sided spectrum factor.
        scale = 1.0 / (n * np.sum(win * win, dtype=np.float64))
        hz = _SR // n
    for first in range(0, len(starts), _BATCH):
        sl = slice(first, first + _BATCH)
        # Advanced indexing gives a private array. Never window the render itself.
        z = audio[starts[sl, None] + offsets]
        if kind == "drums":
            result[sl, 0] = np.mean(z * z, axis=(1, 2), dtype=np.float64)
            continue
        if kind == "mix":
            left, right = z[..., 0], z[..., 1]
            result[sl, 2] = .25 * np.mean((left + right) ** 2, axis=1, dtype=np.float64)
            result[sl, 3] = .25 * np.mean((left - right) ** 2, axis=1, dtype=np.float64)
        # Only the analyzer uses a reduced-precision spectrum.
        z = z.astype(np.float32, copy=False)
        z *= win[None, :, None]
        spec = rfft(z, axis=1)
        power = spec.real ** 2 + spec.imag ** 2
        if kind == "mix":
            result[sl, 0] = scale * power[:, 40 // hz:4000 // hz].sum(
                axis=(1, 2), dtype=np.float64)
            result[sl, 1] = scale * power[:, 4000 // hz:16000 // hz].sum(
                axis=(1, 2), dtype=np.float64)
        else:
            result[sl, 0] = scale * power[:, 4000 // hz:10000 // hz].sum(
                axis=(1, 2), dtype=np.float64)
    return result


def _events(x, y, pos, events, kind, start, stop):
    times = np.asarray(events)
    if times.ndim != 1 or (times.size and times.dtype.kind not in "iu"):
        raise ValueError("Expected an array of source frame indices.")
    src = times[(times >= start) & (times <= stop - _EVENT)].astype(np.intp)
    dst = np.searchsorted(pos, src)
    keep = (dst >= start) & (dst <= stop - _EVENT)
    src, dst = src[keep], dst[keep]
    before = _powers(x, src, kind)[:, 0]
    after = _powers(y, dst, kind)[:, 0]
    # Require usable signal on both sides. Do not report a dB ratio to silence.
    floor = 10. ** ((-38 if kind == "drums" else -55) / 10)
    active = np.minimum(before, after) > floor
    return dst[active], 10 * np.log10(after[active] / before[active])


def _sections(x, y, pos, start, stop):
    # Map each frame center separately to follow small changes in timing.
    dst = np.arange(start, stop - _FRAME + 1, _FRAME)
    src = np.rint(pos[dst + _FRAME // 2]).astype(np.intp) - _FRAME // 2
    keep = (src >= start) & (src <= stop - _FRAME)
    src, dst = src[keep], dst[keep]
    if len(dst) < 5:
        return dst[:0], np.empty((0, 4)), np.empty((0, 4))
    # Average ten observations at a time. Fold a short tail into the last group.
    first = np.arange(0, len(dst), 10)
    if len(dst) - first[-1] < 5:
        first = first[:-1]
    count = np.diff(np.r_[first, len(dst)])
    centers = dst[first] + count * _FRAME // 2

    def average(audio, locations):
        frames = _powers(audio, locations, "mix")
        return np.add.reduceat(frames, first, axis=0) / count[:, None]

    return centers, average(x, src), average(y, dst)


def _balance(centers, a, b):
    """Signed change in treble/body or side/mid, independent of mix gain."""
    def active(pair):
        total = pair.sum(axis=1)
        # Reject quiet sections and bands too far down to form a stable ratio.
        return ((total > 10. ** -4.5) &
                (pair.min(axis=1) > np.maximum(10. ** -6.5, total * 1.e-4)))

    keep = active(a) & active(b)
    before, after = a[keep], b[keep]
    shifts = 10 * np.log10(after / before)
    return centers[keep], shifts[:, 1] - shifts[:, 0]


def measure(x, y, pos, drum_times, vocal_times, start=0, stop=None):
    """Return JSON-safe metrics and at most one signed cue per category.

    pos[i] is the source frame corresponding to render frame i. Both mixes
    and event indices are on the full timeline. Only complete observations
    within [start, stop) on both timelines count. Cue seconds are relative
    to the displayed render. Summary dB = p90 of absolute changes.
    """
    x, y, pos = np.asarray(x), np.asarray(y), np.asarray(pos)
    if (x.ndim != 2 or x.shape[1] != 2 or y.shape != x.shape or
            x.dtype.kind != "f" or y.dtype.kind != "f" or pos.shape != (len(x),)):
        raise ValueError("Expected matching floating-point stereo mixes and a timing map.")
    start, stop = index(start), len(y) if stop is None else index(stop)
    if not 0 <= start <= stop <= len(y):
        raise ValueError("Invalid listening range.")
    result, highlights = {}, []

    def record(kind, locations, changes):
        count = len(changes)
        size = np.abs(changes)
        result[kind] = dict(db=round(float(np.percentile(size, 90)), 4) if count else None,
                            count=count)
        if count:
            best = int(np.argmax(size))
            if size[best] >= _CUE_DB:
                highlights.append(dict(kind=kind, time=(int(locations[best]) - start) / _SR,
                                       db=round(float(changes[best]), 4)))

    for kind, events in (("drums", drum_times), ("vocals", vocal_times)):
        record(kind, *_events(x, y, pos, events, kind, start, stop))
    centers, before, after = _sections(x, y, pos, start, stop)
    record("tone", *_balance(centers, before[:, :2], after[:, :2]))
    record("width", *_balance(centers, before[:, 2:], after[:, 2:]))
    return dict(metrics=result, highlights=highlights)
