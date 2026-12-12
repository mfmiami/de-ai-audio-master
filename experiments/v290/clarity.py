"""Attack-aware stereo balance, wet-only treatments, and their combination (33–38)."""
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from deai_master import _engine as dsp
from .common import SR, amp, db, match
from . import contour, studio


def shape_room(k, wet, lead, pos):
    """Alter the return before the Studio stage sets the 16% RMS ratio."""
    n = len(wet)
    if k in (36, 38):
        for band, trim in [((250, 1000), -.7), ((1000, 4000), -1.5),
                           ((4000, 10000), -2.4), ((10000, 16000), -1.6)]:
            taps = 1025 if band[0] < 500 else 513
            dsp._room_eq(wet, SR, band, taps, amp(trim) - 1, "side")
    if k in (35, 38):
        mask = studio.guard(n, *studio.vocal_events(lead, pos), 26, 45)
        dsp._room_eq(wet, SR, (4000, 10000), 513, amp(-2. * mask) - 1, "stereo")
    if k in (37, 38):
        power = contour.guide(lead, pos)
        voice = gaussian_filter1d(np.sqrt(power), 12)
        relative = 20 * np.log10((voice + 1e-10) / (np.percentile(voice, 97) + 1e-10))
        active = gaussian_filter1d(np.clip((relative + 28) / 23, 0., 1.), 7)
        depth = 1.30 if k == 38 else 2.60
        wet *= amp(contour.curve(-depth * active, n))[:, None]


def _attack_power(z):
    h = signal.firwin(257, [4000, 10000], window=("kaiser", 7.5), pass_zero=False, fs=SR)

    def power(polarity):
        audio = .5 * (z[:, 0] + polarity * z[:, 1])
        band = signal.oaconvolve(audio, h, mode="same")
        return (band.reshape(-1, 240)**2).mean(1)

    return power(1), power(-1)


def attenuate(x, y, pos, lead, drums):
    """Narrow excess 4–10 kHz side energy at consonants and drum hits."""
    n = len(y)
    orig = _attack_power(x)
    a, c = [np.interp(pos[120::240] / 240 - .5, np.arange(len(z)), z) for z in orig]
    b, d = _attack_power(y)
    a, b, c, d = [gaussian_filter1d(q, 3., mode="nearest") for q in (a, b, c, d)]
    vox = studio.vocal_events(lead, pos)
    voice = studio.guard(n, *vox, 26, 45).reshape(-1, 240).mean(1)
    events, w = dsp._stem_attacks(drums, SR)
    hits = studio.guard(n, np.searchsorted(pos, events), w, 21, 32).reshape(-1, 240).mean(1)
    amount = np.maximum(voice, .68 * hits)
    delta = np.clip(db(a * d + 1e-16) - db(c * b + 1e-16), 0., 1.8)
    active = np.clip((db(a + c) - db(np.max(a + c)) + 50) / 15., 0., 1.)
    cut = gaussian_filter1d(-amount * delta * active, 1.)
    share = d / (b + d + 1e-20)
    makeup = np.clip(-db(1 - share + share * amp(cut)**2), 0., .32)
    for change, part in [(cut + makeup, "side"), (makeup, "mid")]:
        gain = amp(contour.curve(change, n)) - 1
        dsp._room_eq(y, SR, (4000, 10000), 257, gain, part)


def _band_power(z):
    mid = .5 * (z[:, 0] + z[:, 1])
    side = .5 * (z[:, 0] - z[:, 1])

    def smooth(w):
        return gaussian_filter1d((w.reshape(-1, 960)**2).mean(1), 3.)

    return smooth(mid), smooth(side)


def shape(x, y, amount=1.):
    """Apply complementary width control to a block with its filter context."""
    out = y.copy()
    idx = np.arange(len(y)) / 960 - .5

    def gain(v):
        return amp(np.interp(idx, np.arange(len(v)), v)) - 1

    for bounds, cap in [((1000, 4000), 1.1), ((10000, 16000), 2.)]:
        h = signal.firwin(385, bounds, window=("kaiser", 7.5), pass_zero=False, fs=SR)
        yr = signal.oaconvolve(y, h[:, None], mode="same", axes=0)
        mx, sx = _band_power(signal.oaconvolve(x, h[:, None], mode="same", axes=0))
        my, sy = _band_power(yr)
        ref = sx / (mx + sx + 1e-14)
        current = sy / (my + sy + 1e-14)
        desired = np.clip(ref + .004, .0001, .9999)
        delta = db(desired * (1 - current) / (current * (1 - desired) + 1e-12))
        activity = np.clip((db(mx + sx) + 71.) / 16, 0., 1.)
        corr = np.clip(delta, -cap, 0.) * amount * activity
        restore = np.clip(-db(1 - current + current * amp(corr)**2), 0., .35)
        m = .5 * (yr[:, 0] + yr[:, 1]) * gain(restore)
        d = .5 * (yr[:, 0] - yr[:, 1]) * gain(restore + corr)
        out[:, 0] += m + d
        out[:, 1] += m - d
    return out


def balance(x, y):
    """Process six-second blocks with a second of context on either side."""
    out = np.empty_like(y)
    for i in range(0, len(y), 6 * SR):
        lo, end = max(0, i - SR), min(len(y), i + 6 * SR)
        hi = min(len(y), end + SR)
        block = shape(x[lo:hi], y[lo:hi])
        out[i:end] = block[i - lo:end - lo]
    return out


def finish(k, x, y, drums, pos, target):
    match(y, target)
    contour.punch(x, y, pos, k, drums)
    contour.transient(x, y, pos, drums)
    contour.restore_level(x, y, pos)
    match(y, target)


def render(k, x, y, stem, pos, target):
    """Use the decoded 33 print for 34 and the corresponding 19 print otherwise."""
    if k == 34:
        y = balance(x, y)
        match(y, target)
    else:
        lead, drums = stem("lead"), stem("drums")
        attenuate(x, y, pos, lead, drums)
        if k == 38:
            y = balance(x, y)
        contour.body(x, y, .48 if k == 38 else .29)
        contour.vocal(x, y, pos, .55 if k == 38 else .34, lead)
        finish(k, x, y, drums, pos, target)
    return y, pos, 2903
