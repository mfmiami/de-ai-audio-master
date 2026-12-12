"""Section tone, vocal detail and linked timing experiments for versions 20–27."""

import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from deai_master import _engine as dsp

from .common import SR, active_bands, amp, db, local_error, match, powers, printed, rms


_HOP = SR // 200  # 5 ms
_PRESENCE = (4000, 10000)


def energy(z, hi=False):
    """Stereo power per 5 ms, with optional continuous 4–10 kHz filtering."""
    if hi:
        h = signal.firwin(257, _PRESENCE, window=("kaiser", 7.5), pass_zero=False, fs=SR)
    blocks, tail = divmod(len(z), _HOP)
    out = np.zeros(blocks + bool(tail))
    for ch in range(2):
        b = signal.oaconvolve(z[:, ch], h, mode="same") if hi else z[:, ch]
        out[:blocks] += .5 * (b[:blocks * _HOP].reshape(-1, _HOP) ** 2).mean(axis=1)
        if tail:
            out[-1] += .5 * (b[-tail:] ** 2).mean()
    return out


def guide(z, pos, hi=False):
    """Project original stem or mix energy onto the current master timeline."""
    f = energy(z, hi)
    centers = np.minimum(np.arange(0, len(pos), _HOP) + _HOP // 2, len(pos) - 1)
    return np.interp(pos[centers] / _HOP - .5, np.arange(len(f)), f)


def curve(v, length):
    """Shape-preserving interpolation with flat endpoints outside the 5 ms grid."""
    if len(v) < 2:
        return np.full(length, v[0] if len(v) else 0., dtype=float)
    t = _HOP // 2 + _HOP * np.arange(len(v))
    fn = PchipInterpolator(t, v, extrapolate=False)
    out = np.empty(length)
    for i in range(0, length, SR):
        sl = slice(i, min(i + SR, length))
        out[sl] = fn(np.clip(np.arange(sl.start, sl.stop), t[0], t[-1]))
    return out


def body(x, y, strength):
    """Match the reference in eight bands with bounded stereo-linked corrections."""
    a, b = (dsp._room_power(z, SR) for z in (x, y))
    total = a.sum(axis=1)
    moves = []
    lengths = (4097, 2049, 1025, 513, 513, 513, 513, 513)
    limits = (.24, .21, .18, .16, .17, .32, .19, .33)
    for i, (edge, taps, cap) in enumerate(zip(dsp._ROOM_BANDS, lengths, limits)):
        mask = (a[:, i] > total * (1e-4 if i < 6 else 1e-7)) & (total > total.max() * .001)
        error = db(a[:, i]) - db(b[:, i])
        d = np.where(mask, np.clip(strength * error, -cap, cap), 0.)
        dsp._room_eq(y, SR, edge, taps, dsp._room_gain(d, len(y), SR, seconds=2), "stereo")
        moves.append([float(d.min()), float(d.max())])
    return moves


def vocal(x, y, pos, amount, lead):
    """Use the lead stem to weight the 4–10 kHz correction in the stereo mix."""
    voice = gaussian_filter1d(guide(lead, pos, True), 5.)
    a, b = guide(x, pos, True), energy(y, True)
    weight = np.clip(voice / (gaussian_filter1d(a, 5.) + 1e-10) * 4., 0., 1.)
    weight *= np.clip((db(voice) - db(voice.max()) + 48.) / 15., 0., 1.)
    w = .30 + .70 * weight
    source = db(gaussian_filter1d(a, 1.8, mode="nearest"))
    err = source - db(gaussian_filter1d(b, 1.8, mode="nearest"))
    active = np.clip((source - db(a.max()) + 50.) / 12., 0., 1.)
    delta = gaussian_filter1d(w * active * np.clip(amount * err, -.7, .7), 1.1)
    dsp._room_eq(y, SR, _PRESENCE, 257, amp(curve(delta, len(y))) - 1, "stereo")
    return dict(amount=amount, max_db=float(abs(delta).max()), rms_db=float(rms(delta)))


def _peaks(z, events, before=96, after=960):
    return np.array([np.max(abs(z[max(0, i - before):i + after])) for i in events])


def _apply_hits(y, dst, changes, protection):
    """Apply drum gain to both channels and partially undo it on consonants."""
    if not len(dst):
        return 0.
    g = dsp._room_envelope(len(y), SR, dst, np.maximum(changes, 0.))
    g -= dsp._room_envelope(len(y), SR, dst, np.maximum(-changes, 0.))
    y *= amp(g)[:, None]
    dsp._room_eq(y, SR, _PRESENCE, 257, amp(-protection * g) - 1, "stereo")
    return float(abs(g).max())


def punch(x, y, pos, k, drums):
    """Match peaks at 1 ms drum detections against their original levels."""
    loc, _ = dsp._stem_attacks(drums, SR)
    loc = loc[(loc > SR * .01) & (loc < len(x) - SR * .04)]
    dst = np.searchsorted(pos, loc)
    a, b = _peaks(x, loc), _peaks(y, dst)
    scale, cap = (.64, .22) if k == 20 else (.88, .32)
    error = scale * 20 * np.log10((a + 1e-9) / (b + 1e-9))
    d = np.where(np.minimum(a, b) > .01, np.clip(error, -cap, cap), 0.)
    _apply_hits(y, dst, d, .85)
    return dict(scale=scale, cap_db=cap, event_count=len(loc),
                peak_change_db=float(abs(d).max(initial=0.)))


def _sustain_fix(x, y, mapped, drums):
    # Preserve the intermediate detector's original single-precision analysis.
    hop = 144
    power = np.maximum.reduceat(abs(drums.astype(np.float32)).max(axis=1),
                                np.arange(0, len(drums), hop))
    history = signal.lfilter(np.ones(12) / 12, [1], np.r_[0., power[:-1]])
    novelty = 20 * np.log10((power + 1e-6) / (history + 1e-6))
    events = signal.find_peaks(novelty, height=4, distance=17)[0]
    use = (events > 16) & (events < len(power) - 20) & (power[events] > .035 * power.max())
    loc = events[use] * hop
    dst = np.searchsorted(mapped, loc)
    a, b = _peaks(x, loc, 144, 1056), _peaks(y, dst, 144, 1056)
    err = 20 * np.log10((a + 1e-9) / (b + 1e-9))
    err[np.minimum(a, b) < .01] = 0.
    changes = np.sign(err) * np.minimum(np.maximum(0., abs(err) - .035) * .81, .25)
    _apply_hits(y, dst, changes, .92)


def transient(x, y, mapped, drums):
    """Check drum attacks on a wider 5 ms grid and correct the remaining error."""
    level = np.maximum.reduceat(abs(drums).max(axis=1), np.arange(0, len(drums), _HOP))
    hist = signal.lfilter(np.ones(8) / 8, [1], np.r_[0., level[:-1]])
    rise = db(((level + 1e-6) / (hist + 1e-6)) ** 2)
    e = signal.find_peaks(rise, height=3, distance=10)[0]
    loc = e[(e > 8) & (e < len(level) - 15) & (level[e] > .02 * level.max())] * _HOP
    dst = np.searchsorted(mapped, loc)
    a, b = _peaks(x, loc), _peaks(y, dst)
    d = np.clip(20 * np.log10((a + 1e-6) / (b + 1e-6)) * .73, -.27, .27)
    peak = _apply_hits(y, dst, d, .93)
    return dict(events=len(loc), max_gain_db=peak)


def _center_width(x, y):
    """Trim excess side energy, compensating the center to retain band energy."""
    a, w = powers(x)
    _, v = powers(y)
    target = active_bands(a, len(y))
    for j, limit in [(2, .48), (3, .95), (4, 1.25), (5, 1.4)]:
        q = np.clip(v[:, j], 1e-5, .99999)
        m = np.clip(w[:, j] + .005, 1e-5, .99999)
        trim = .80 * db(m * (1 - q) / (q * (1 - m)))
        d = np.where(target[:, j], np.clip(trim, -limit, 0), 0.)
        norm = np.minimum(.34, -db(1 - q + q * 10 ** (d / 10)))
        for mode, change in [("mid", norm), ("side", d + norm)]:
            gain = dsp._room_gain(change, len(y), SR, seconds=2)
            dsp._room_eq(y, SR, dsp._ROOM_BANDS[j], 1025 if j == 2 else 513, gain, mode)


def _activity(z, seconds):
    val = gaussian_filter1d(np.sqrt(z), seconds * 200, mode="nearest")
    return np.clip(val / (np.percentile(val, 95) + 1e-9), 0, 1)


def _offset(k, pos, stem, grid):
    if k == 21:
        return -.25 * (pos - grid)
    if k == 26:
        return .275 * (pos - grid)
    if k == 27:
        instruments = [guide(stem(role), pos) for role in ("keys", "synth", "guitar")]
        env = gaussian_filter1d(np.sqrt(sum(instruments)), 460, mode="reflect")
        control = (env - env.mean()) / max(np.ptp(env), 1e-7)
        fade, rate, cap, eps = 1200, .00090, 48 * 7, 1e-9
    else:
        if k == 22:
            control = _activity(guide(stem("lead"), pos), 1.15) - .50
        elif k == 23:
            control = _activity(guide(stem("drums"), pos), .9) - .50
        else:
            control = (_activity(guide(stem("lead"), pos), 1.6)
                       - _activity(guide(stem("drums"), pos), 1.6))
        fade, rate, cap, eps = 800, .00070, 48 * 4, 1e-12
    i = np.arange(len(control))
    taper = np.sin(np.clip(np.minimum(i, i[::-1]) / fade, 0, 1) * np.pi / 2) ** 2
    shape = control * taper
    gain = min(cap, rate * _HOP / (abs(np.diff(shape)).max(initial=0.) + eps))
    return curve(shape * gain, len(pos))


def _timing(k, pos, stem):
    if k in (20, 25):
        return None, pos
    grid = np.arange(len(pos), dtype=float)
    offset = _offset(k, pos, stem, grid)
    t = grid + offset
    t[0], t[-1] = 0., len(t) - 1.
    mapped = np.interp(t, grid, pos)
    rate = np.diff(mapped)
    if (rate.min() <= .997 or rate.max() >= 1.003 or abs(1200 * np.log2(rate)).max() > 3.5
            or abs(mapped - grid).max() > .020 * SR or abs(offset).max() > .012 * SR):
        raise ValueError("Timing adjustment exceeds the experimental limits")
    return t, mapped


def warp(y, t):
    """Lanczos-24 sampling with one continuous position map for both channels."""
    dst = np.empty((len(t), 2), dtype=y.dtype)
    ks = np.arange(-23, 25)
    for i in range(0, len(t), 12000):
        sl = slice(i, i + 12000)
        loc = np.floor(t[sl]).astype(int)
        w = (t[sl] - loc)[:, None] - ks[None, :]
        w = np.sinc(w) * np.sinc(w / 24)
        w /= w.sum(axis=1, keepdims=True)
        ix = np.clip(loc[:, None] + ks, 0, len(y) - 1)
        for c in range(2):
            dst[sl, c] = np.einsum("ij,ij->i", y[ix, c], w)
    return dst


def _adjust_levels(x, y, mapped, amount, limit, sigma):
    centers, error, use = local_error(x, y, mapped)
    if not len(centers):
        return 0.
    g = gaussian_filter1d(np.where(use, np.clip(amount * error, -limit, limit), 0.),
                          sigma, mode="nearest")
    if len(g) == 1:
        y *= amp(g[0])
    else:
        f = PchipInterpolator(centers, g, extrapolate=False)
        for j in range(0, len(y), SR):
            idx = np.clip(np.arange(j, min(j + SR, len(y))), centers[0], centers[-1])
            y[j:j + SR] *= amp(f(idx))[:, None]
    return float(abs(g).max())


def restore_level(x, y, mapped):
    """Apply bounded corrections from overlapping 400 ms reference windows."""
    maximum = _adjust_levels(x, y, mapped, .70, .235, .94)
    return dict(max_db=maximum, smooth_ms=94)


def render(k: int, x, y, stem, pos, target):
    """Process a writable version 19 master and return audio, map and dither seed."""
    if k not in range(20, 28):
        raise ValueError("Expected a contour version from 20 to 27")
    if k >= 25:
        _center_width(x, y)
    body(x, y, .46 if k >= 25 else .54)
    vocal(x, y, pos, .56 if k >= 25 else .62, stem("lead"))
    match(y, target)
    t, mapped = _timing(k, pos, stem)
    if t is not None:
        y = warp(y, t)
        del t
    drums = stem("drums")
    restore_level(x, y, mapped)
    punch(x, y, mapped, k, drums)
    if k >= 22:
        _sustain_fix(x, y, mapped, drums)
    if k >= 25:
        transient(x, y, mapped, drums)
    match(y, target)
    if k < 24:
        return y, mapped, 2903

    # The second level pass used the decoded first print. Version 24 alone
    # added the 5 ms transient correction between the two prints.
    y = printed(y, 2903)
    if k == 24:
        transient(x, y, mapped, drums)
    _adjust_levels(x, y, mapped, .6, .17, 1.1)
    match(y, target)
    return y, mapped, 2904
