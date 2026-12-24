"""Conservative, constant-offset proposals from three stereo regions."""
from pathlib import Path

import numpy as np
from scipy import signal
import soundfile as sf

from .common import SR


def _evidence(x, y):
    a = x[1:] - .92 * x[:-1]
    b = y[1:] - .92 * y[:-1]
    scale = np.sqrt(np.sum(a * a) * np.sum(b * b))
    if scale < 1.e-9:
        return None
    r = sum(signal.correlate(right, left, method="fft") for left, right in zip(a.T, b.T))
    zero = len(a) - 1
    limit = min(SR // 4, len(x) // 3)
    lag = int(np.argmax(r[zero - limit:zero + limit + 1])) - limit
    value = r[zero + lag] / scale
    if value < .16:
        return None
    return 0 if value - r[zero] / scale < .06 else lag


def offsets(mix, stems):
    """Positive lag means the stem is late. Never shift a single channel."""
    shortest = min(sf.info(p).frames for p in [mix, *stems])
    if shortest < SR:
        raise ValueError("Use matching stems of at least one second.")
    span = min(SR, shortest // 3)
    starts = (0, (shortest - span) // 2, shortest - span)

    def passages(path):
        with sf.SoundFile(path) as f:
            parts = []
            for start in starts:
                f.seek(start)
                x = f.read(span)
                if x.shape != (span, 2) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid audio in {Path(path).name}")
                parts.append(x)
            return np.stack(parts)

    original = passages(mix)

    def vote(parts):
        lags = [_evidence(x, y) for x, y in zip(original, parts)]
        votes = [i for i in lags if i is not None]
        if len(votes) < 2 or max(votes) - min(votes) > 1:
            return 0
        lag = max(votes, key=votes.count)
        return lag if abs(lag) > 1 else 0

    def match(bus):
        # Ignore synthetic edges at the ends of the short analysis regions.
        cap = min(SR // 4, span // 4)
        x, y = original[:, cap:-cap], bus[:, cap:-cap]
        return np.sum(x * y) / max(1.e-12, np.sqrt(np.sum(x * x) * np.sum(y * y)))

    total = np.zeros_like(original)
    shifted = np.zeros_like(original)
    proposed = []
    for path in stems:
        parts = passages(path)
        lag = vote(parts)
        proposed.append(lag)
        total += parts
        if lag > 0:
            shifted[:, :-lag] += parts[:, lag:]
        elif lag < 0:
            shifted[:, -lag:] += parts[:, :lag]
        else:
            shifted += parts

    base = match(total)
    best = match(shifted) if any(proposed) else base
    common = vote(total)
    if common:
        together = match(np.roll(total, -common, axis=1))
        if together > best + .002:
            proposed, best = [common] * len(stems), together
    return proposed if best > base + .005 else [0] * len(stems)
