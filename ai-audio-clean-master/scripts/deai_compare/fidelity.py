"""Optional source-referenced finishing passes for Vocal Dance comparisons.

The reference and the print share a sample rate but have slightly different
timelines. Compare their short windows using the master-to-source map. Only
the existing print is adjusted. Never mix an unaligned source into it.
"""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d as smooth, maximum_filter1d

from . import contour, dsp, studio
from .common import SR, amp, db, match, printed, window_centers, window_mean

_HOP = SR // 200
# Per band, low to high: FIR length, smoothing in 5 ms hops, dB limits for
# attenuation, boost and side adjustment, then the small air-band target.
_BANDS = (
    (4097, 29, 1.70, 1.10, .08, 0.),
    (2049, 22, 1.45, 1.00, .35, 0.),
    (1025, 16, 1.25, 1.00, .70, 0.),
    (513, 13, 1.15, 1.00, 1.50, 0.),
    (513, 6, 1.50, 1.00, 3.40, 0.),
    (513, 7, 3.80, 2.30, 4.60, 0.),
    (513, 8, 12.0, 2.30, 3.00, .12),
    (513, 11, 8.0, 1.45, 2.50, .22),
)


def _band(audio, edges, taps):
    h = signal.firwin(taps, edges, fs=SR, pass_zero=False, window=("kaiser", 7.8))
    return signal.oaconvolve(audio, h[:, None], mode="same", axes=0)


def _powers(z):
    """Mid and side power in non-overlapping 5 ms windows."""
    mid = .5 * (z[:, 0] + z[:, 1])
    side = .5 * (z[:, 0] - z[:, 1])
    return np.stack([window_mean(v, _HOP, power=True) for v in (mid, side)], axis=1)


def _project(values, pos):
    centers = window_centers(pos, _HOP)
    grid = np.arange(len(values))
    if values.ndim == 1:
        return np.interp(centers, grid, values)
    return np.stack([np.interp(centers, grid, v) for v in values.T], axis=1)


def _gains(before, after, i):
    """Limit total level and rebalance the side channel at near-constant power."""
    _, sigma, cut, boost, width, target = _BANDS[i]
    a, b = (smooth(v, sigma, axis=0, mode="nearest") for v in (before, after))
    r, p = a.sum(1), b.sum(1)
    ref, post = db(r), db(p)
    floor = max(-84. if i < 6 else -99., ref.max() - 54.)
    active = np.clip((ref - floor) / 22., 0., 1.)
    gain = np.clip((ref - post + target) * .94, -cut, boost)
    # Permit a cut if the print has energy in a silent reference band.
    gain *= np.maximum(active, np.clip((post + 91.) / 20., 0., 1.) * (gain < 0))
    u = np.clip(a[:, 1] / (r + 1e-18), .0003, .9997)
    v = np.clip(b[:, 1] / (p + 1e-18), .0003, .9997)
    relative = db(u * (1 - v)) - db(v * (1 - u))
    shift = np.clip(relative * .85, -width, width * .46) * active
    makeup = np.clip(-db(1. - v + v * amp(shift) ** 2), -.65, .95)
    return smooth(gain + makeup, 2.), smooth(gain + makeup + shift, 2.)


def _restore_bands(x, base, pos):
    # Analyze the same input in every band. Add only the correction signal,
    # keeping the untouched full-range path at unity, including the edges.
    y = base.copy()
    n = len(y)
    for i, (edge, spec) in enumerate(zip(dsp._ROOM_BANDS, _BANDS, strict=True)):
        before = _project(_powers(_band(x, edge, spec[0])), pos)
        z = _band(base, edge, spec[0])
        mid, side = _gains(before, _powers(z), i)
        gm, gs = (amp(contour.curve(v, n)) - 1. for v in (mid, side))
        for j in range(0, n, SR * 2):
            sl = slice(j, j + 2 * SR)
            delta_mid = (z[sl, 0] + z[sl, 1]) * (.5 * gm[sl])
            delta_side = (z[sl, 0] - z[sl, 1]) * (.5 * gs[sl])
            y[sl, 0] += delta_mid + delta_side
            y[sl, 1] += delta_mid - delta_side
        del z, gm, gs
    return y


def _envelope(n, events, weights, hold, release):
    env = studio.guard(n, events, np.maximum(weights, 0), hold, release)
    env -= studio.guard(n, events, np.maximum(-weights, 0), hold, release)
    return env


def _restore_attacks(x, y, pos, drums, lead):
    loc, strength = dsp._stem_attacks(drums, SR)
    use = (loc > SR * .012) & (loc < len(x) - SR * .05)
    if not use.any():
        return
    loc, strength = loc[use], strength[use]
    dst = np.searchsorted(pos, loc)
    a, b = contour._peaks(x, loc), contour._peaks(y, dst)
    error = 20 * np.log10((a + 1e-9) / (b + 1e-9))
    steps = np.clip(error * (.83 + .16 * strength), -1.38, 1.38)
    steps *= np.clip((20 * np.log10(np.minimum(a, b) + 1e-9) + 49.) / 20., 0., 1.)
    env = _envelope(len(y), dst, steps, 20, 24)
    y *= amp(env)[:, None]
    vox = studio.guard(len(y), *studio.vocal_events(lead, pos), 26, 42)
    dsp._room_eq(y, SR, (4000, 10000), 257, amp(-env * (.66 + .32 * vox)) - 1, "stereo")


def matched(x, base, stem, pos, target):
    """42. Follow local tone, stereo balance, and vocal and drum envelopes."""
    y = _restore_bands(x, base, pos)
    drums, lead = stem("drums"), stem("lead")
    match(y, target)
    _restore_attacks(x, y, pos, drums, lead)
    contour.vocal(x, y, pos, .78, lead)
    contour.transient(x, y, pos, drums)
    contour.body(x, y, .72)
    contour._adjust_levels(x, y, pos, .86, .36, .89)
    match(y, target)
    return printed(y, 2910)


def _bass(x, y, pos):
    low = signal.butter(3, 145, fs=SR, output="sos")
    before = _project(contour.energy(signal.sosfiltfilt(low, x, axis=0)), pos)
    bass = signal.sosfiltfilt(low, y, axis=0)
    a, b = (db(smooth(v, 4.2)) for v in (before, contour.energy(bass)))
    gate = np.clip((np.minimum(a, b) - max(-66., a.max() - 42.)) / 15., 0., 1.)
    move = smooth(gate * np.clip((a - b) * .87, -1.12, .95), 1.7)
    y += bass * (amp(contour.curve(move, len(y))) - 1)[:, None]


def _crests(audio, events):
    level = abs(audio).max(1)
    where = []
    for i in events:
        left = max(0, i - 96)
        where.append(left + level[left:i + 960].argmax())
    where = np.asarray(where, dtype=int)
    return level[where], where


def _short_peaks(x, y, drums, pos):
    loc, _ = dsp._stem_attacks(drums, SR)
    ev = loc[(loc > 960) & (loc < len(y) - SR // 20)]
    if not len(ev):
        return
    a, _ = _crests(x, ev)
    b, centers = _crests(y, np.searchsorted(pos, ev))
    active = np.clip((db(np.minimum(a, b) ** 2) + 52.) / 22., 0., 1.)
    error = 20 * np.log10((a + 1e-7) / (b + 1e-7))
    env = _envelope(len(y), centers, np.clip(error * .86, -.58, .58) * active, 5, 13)
    y *= amp(env)[:, None]
    dsp._room_eq(y, SR, (3700, 12800), 257, amp(-.85 * env) - 1, "stereo")


def anchored(x, base, stem, pos, target):
    """44. Restore the short bass envelope and the location of drum crests."""
    y = base.copy()
    _bass(x, y, pos)
    drums = stem("drums")
    contour.vocal(x, y, pos, .68, stem("lead"))
    contour._adjust_levels(x, y, pos, .69, .13, .58)
    match(y, target)
    _short_peaks(x, y, drums, pos)
    contour.transient(x, y, pos, drums)
    match(y, target)
    return printed(y, 2910)


CROSSOVERS_HZ = (760, 6850)
PROCESSED_SHARES = (.34, .055, .165)


def _three_band(raw, processed):
    """Apply complementary linear-phase crossovers to the difference only.

    Leave an identical input untouched and avoid a separate delay or phase
    shift per band. The two crossover filters have unity gain at DC.
    """
    low, middle, high = PROCESSED_SHARES
    delta = processed - raw
    y = raw + high * delta
    for hz, taps, gain in ((CROSSOVERS_HZ[1], 513, middle - high),
                           (CROSSOVERS_HZ[0], 1025, low - middle)):
        h = signal.firwin(taps, hz, fs=SR, window=("kaiser", 8.6))
        y += gain * signal.oaconvolve(delta, h[:, None], mode="same", axes=0)
    return y


def direct(x, processed, pos, target, *, blend="standard"):
    """Blend the aligned, level-matched direct path before the room return."""
    raw = contour.warp(x, pos)
    match(raw, target)
    if blend == "three-band":
        return _three_band(raw, processed)
    if blend == "light":
        return raw + .065 * (processed - raw)
    if blend == "standard":
        return .88 * raw + .12 * processed
    raise ValueError(f"Unknown direct blend: {blend}")


def presence(k, x, base, stem, pos, target):
    """Match one broad presence band (57) or nine narrower bands (58)."""
    if k not in (57, 58):
        raise ValueError(f"Unknown presence treatment: {k}")
    edges = (1400, 5800) if k == 57 else (
        320, 508, 805, 1277, 2027, 3217, 5107, 8107, 12869, 16600)
    vocal = contour.guide(stem("lead"), pos)
    total = contour.guide(x, pos)
    weight = np.clip(smooth(vocal, 7.) / (smooth(total, 7.) + 1e-9) * 3., 0., 1.)
    y = base.copy()
    for low, high in zip(edges, edges[1:]):
        sos = signal.butter(4, (low, high), fs=SR, btype="bandpass", output="sos")
        ref = _project(contour.energy(signal.sosfiltfilt(sos, x, axis=0)), pos)
        band = signal.sosfiltfilt(sos, base, axis=0)
        sigma = 4.3 if k == 57 else min(16., 4.3 + 3600. / low)
        a, b = (db(smooth(v, sigma)) for v in (ref, contour.energy(band)))
        active = np.clip((np.minimum(a, b) - max(-90., a.max() - 47.)) / 16., 0., 1.)
        cap = .82 if k == 57 else 1.34
        shift = np.clip((a - b) * (.6 + .36 * weight), -cap, cap)
        gain = smooth(active * shift, 1.8)
        y += band * (amp(contour.curve(gain, len(y))) - 1.)[:, None]
        del band
    contour.body(x, y, .65)
    return anchored(x, y, stem, pos, target)


_WARM_BANDS = (
    ((70, 340), .16, 2049),
    ((1350, 3300), .095, 513),
    ((5850, 12100), -.18, 513),
    ((12100, 21700), -.32, 513),
)


def warm(x, base, stem, pos, target):
    """59. A gentle warm tilt on 57, followed by a drum-crest check."""
    y = base.copy()
    for band, gain, taps in _WARM_BANDS:
        dsp._room_eq(y, SR, band, taps, amp(gain) - 1., "stereo")
    match(y, target)
    drums = stem("drums")
    _short_peaks(x, y, drums, pos)
    contour.transient(x, y, pos, drums)
    match(y, target)
    return printed(y, 2910)


def fade_edges(base, *, fade_ms=(12, 24)):
    """End at zero and dither only the edited frames of an existing 24-bit print."""
    y = base.copy()
    start, tail = (round(ms * SR / 1000) for ms in fade_ms)
    if min(start, tail) < 2:
        raise ValueError("Each fade needs at least two samples")
    if len(y) < start + tail:
        raise ValueError("The opening and closing fades would overlap")
    for i, segment in enumerate((y[:start], y[-tail:][::-1])):
        gain = .5 - .5 * np.cos(np.linspace(0., np.pi, len(segment)))
        segment[:] = printed(segment * gain[:, None], 2911 + i)
        segment[0] = 0.
    return y


DRUM_BAND_HZ = 705
DRUM_GAIN_LIMIT_DB = .92


def _drum_body_gain(x, base, low, src, dst):
    """Level correction below 705 Hz. Keep stereo gain near unity at crests."""
    n = SR // 40
    rise, lead, release = (round(ms * SR / 1000) for ms in (7, 2, 18))
    window = np.r_[np.sin(np.linspace(0., np.pi / 2, rise)) ** 2,
                   np.ones(lead + n), np.cos(np.linspace(0., np.pi / 2, release)) ** 2]
    start = rise + lead
    hit = slice(start, start + n)
    envelope = np.zeros(len(base))
    for i, j in zip(src, dst, strict=True):
        if j < start or j + n + release > len(base):
            continue
        sl = slice(j - start, j + n + release)
        z = base[sl]
        power = np.mean(z[hit] ** 2, axis=1)
        a, b = db(np.mean(x[i:i + n] ** 2)), db(power.mean())
        if min(a, b) < -48. or abs(a - b) < .035:
            continue
        peak = abs(z[start - 96:start + 960]).max()
        if peak < 1.e-5:
            continue
        protect = np.clip((abs(z).max(axis=1) / peak - .79) / .125, 0., 1.)
        pad = maximum_filter1d(protect, 79, mode="nearest")
        factor = window * np.clip(1. - smooth(pad, 26., mode="nearest"), 0., 1.)
        # Only the part of the low band correlated with the full mix can
        # repair its level. Skip hits with too little usable bass energy.
        cross = np.mean(low[j:j + n] * z[hit], axis=1)
        available = np.sum(factor[hit] * cross) / np.sum(power)
        if available <= .1:
            continue
        move = np.clip((a - b) * .62 / available, -DRUM_GAIN_LIMIT_DB, DRUM_GAIN_LIMIT_DB)
        delta = move * np.clip((min(a, b) + 48.) / 18., 0., 1.) * factor
        # Overlapping tails must not sum above the individual gain limit.
        part = envelope[sl]
        np.copyto(part, delta, where=abs(delta) > abs(part))
    return envelope


def drum_body(x, base, stem, pos, target):
    """84. Correct 25 ms drum levels on 73, then recheck peaks and loudness."""
    drums = stem("drums")
    events, _ = dsp._stem_attacks(drums, SR)
    src = events[(events > SR * .06) & (events < len(x) - SR * .09)]
    if not len(src):
        return base.copy()
    filt = signal.butter(3, DRUM_BAND_HZ, fs=SR, output="sos")
    low = signal.sosfiltfilt(filt, base, axis=0)
    gain = _drum_body_gain(x, base, low, src, np.searchsorted(pos, src))
    y = base.copy()
    for i in range(0, len(y), 2 * SR):
        sl = slice(i, i + 2 * SR)
        y[sl] += (amp(gain[sl]) - 1.)[:, None] * low[sl]
    del low, gain
    _short_peaks(x, y, drums, pos)
    contour.transient(x, y, pos, drums)
    match(y, target)
    y = printed(y, 2914)
    y[[0, -1]] = 0.
    return y


def adaptive_warmth(x, base, stem, pos, target):
    """Back off the tonal tilt in darker passages and at drum and vocal attacks."""
    drums = stem("drums")
    events, weights = dsp._stem_attacks(drums, SR)
    protect = studio.guard(len(x), np.searchsorted(pos, events), weights, 21, 48)
    voice = studio.guard(len(x), *studio.vocal_events(stem("lead"), pos), 32, 51)
    np.maximum(protect, voice, out=protect)
    del voice
    level = db(smooth(contour.energy(base), 46.))
    brightness = db(smooth(contour.energy(base, True), 46.)) - level
    active = level > level.max() - 35.
    middle = np.median(brightness[active]) if active.any() else -17.
    tilt = .78 * np.clip(1. + (brightness - middle) / 12., .25, 1.25)
    motion = contour.curve(smooth(tilt, 17.), len(x))
    y = base.copy()
    for band, gain, taps in _WARM_BANDS:
        weight = .8 if band[0] > 1000 else .48
        change = gain * motion * (1 - weight * protect)
        dsp._room_eq(y, SR, band, taps, amp(change) - 1., "stereo")
    del protect, motion, change
    match(y, target)
    _short_peaks(x, y, drums, pos)
    contour.transient(x, y, pos, drums)
    match(y, target)
    return printed(y, 2910)
