"""Beat-anchored stereo time maps for the two post-Balance trials."""
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from . import clarity, contour
from .common import SR, window_mean


def kick_grid(drums, bpm):
    """Fit kick anchors to the neighborhood of the supplied tempo, in milliseconds."""
    low = signal.sosfilt(signal.butter(3, 150, fs=SR, output="sos"), drums.mean(1))
    power = np.sqrt(window_mean(low, SR // 1000, power=True))
    rise = np.maximum(gaussian_filter1d(power, 5) - gaussian_filter1d(power, 25), 0.)
    peaks = signal.find_peaks(rise, distance=round(.6 * 60000 / bpm),
                              height=np.percentile(rise, 89))[0]
    if len(peaks) < 4 or not rise[peaks].sum():
        raise ValueError("Too few kick anchors for the timing experiment")
    candidates = np.arange(round(bpm) - 3., round(bpm) + 4., .001)
    strength = []
    for chunk in np.array_split(candidates, 32):
        phasors = np.exp(2j * np.pi * chunk[:, None] * peaks[None, :] / 60000)
        strength.extend(abs(phasors @ rise[peaks] / sum(rise[peaks])))
    period = 60000 / candidates[np.argmax(strength)]
    times, ids = [peaks[0]], [0]
    for t in peaks[1:]:
        steps = int(round((t - times[-1]) / period))
        if steps > 0 and abs(t - times[-1] - steps * period) < max(55., steps * 4.):
            ids.append(ids[-1] + steps)
            times.append(t)
    if len(times) < 4 or max(strength) < .25:
        raise ValueError("No stable kick grid near the supplied tempo")
    return np.interp(np.arange(ids[-1] + 1), ids, times)


def grid_map(k, pos, beats_ms, backbeat_start=0.):
    """Leave incomplete phrases and both endpoints fixed."""
    beat = np.searchsorted(pos, beats_ms * (SR / 1000))
    grid = np.arange(len(pos), dtype=float)
    shift = np.zeros(len(pos))
    steps, amount = {39: (32, 3.4), 40: (2, -.17)}[k]
    period = np.median(np.diff(beats_ms))
    for j in range(0, len(beat) - steps, steps):
        start, end = beat[j], beat[j + steps]
        if steps == 2 and (beats_ms[j] < backbeat_start * 1000 or
                           (np.diff(beats_ms[j:j + 3]) > period + 30).any()):
            continue
        phase = (grid[start:end] - start) / (end - start)
        shift[start:end] = amount * (SR / 1000) * np.sin(np.pi * phase)**2
    shift[0] = shift[-1] = 0.
    if not shift.any():
        raise ValueError("No complete beat groups for this timing experiment")
    for _ in range(6):
        t = grid + shift
        mapped = np.interp(t, grid, pos)
        if (np.all(np.diff(t) > 0) and np.max(np.abs(mapped - grid)) <= .020 * SR
                and np.max(np.abs(1200 * np.log2(np.diff(mapped)))) <= 3.5):
            return t, mapped
        shift *= .91
    raise ValueError("Timing exceeds 3.5 cents or 20 ms")


def render(k, x, y, drums, pos, target, bpm, backbeat_start):
    t, mapped = grid_map(k, pos, kick_grid(drums, bpm), backbeat_start)
    z = contour.warp(y, t)
    clarity.finish(k, x, z, drums, mapped, target)
    return z, mapped, 2903
