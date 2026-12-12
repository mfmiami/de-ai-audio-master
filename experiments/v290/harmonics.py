"""Oversampled harmonic returns and their matched control, versions 28–32."""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from deai_master import _engine as dsp

from .common import SR, match, rms
from .contour import body, curve, energy, punch, restore_level, transient, vocal


# Stem roles, input band, drive, asymmetry, output band, fraction of mix RMS.
_RETURNS = {
    28: (("keys", "synth", "guitar"), (220, 6400), 1.28, .075, (520, 14600), .013),
    29: (("bass",), (42, 440), 1.45, .11, (125, 2600), .011),
    30: (("percussion", "drums"), (2400, 9300), 1.08, .10, (6500, 18100), .0035),
}


def _bandpass(z, edges):
    sos = signal.butter(3, edges, btype="bandpass", output="sos", fs=SR)
    return signal.sosfiltfilt(sos, z, axis=0)


def _distortion(z, drive, asym):
    """Oversample in padded blocks, keeping the drive constant across the track."""
    reference = max(float(np.percentile(abs(z[::5]), 99.7)), 1e-5)
    out = np.empty_like(z)
    for i in range(0, len(z), SR * 3):
        end = min(i + SR * 3, len(z))
        a, b = max(0, i - 1024), min(end + 1024, len(z))
        for c in range(2):
            u = signal.resample_poly(z[a:b, c], 8, 1) / reference
            delta = np.tanh(drive * u + asym * u * u) / drive - u
            out[i:end, c] = signal.resample_poly(delta, 1, 8)[i - a:end - a] * reference
    # Remove the component parallel to the original stem before filtering.
    scale = np.sum(z * out) / (np.sum(z * z) + 1e-16)
    out -= scale * z
    return out


def _stem_color(stem, pos, y, roles, input_band, drive, asym, output_band, budget):
    z = stem(roles[0])
    for role in roles[1:]:
        z += stem(role)
    z = _bandpass(z, input_band)
    out = _distortion(z, drive, asym)
    del z
    out = _bandpass(out, output_band)
    for c in range(2):
        out[:, c] = dsp.lanczos_resample_variable(out[:, c], pos, a_lz=8)

    loc, weight = dsp._stem_attacks(stem("drums"), SR)
    if len(loc):
        mask = dsp._room_envelope(len(y), SR, np.searchsorted(pos, loc),
                                  np.minimum(weight * 2., 1.))
        out *= 1. - .86 * mask[:, None]
        del mask

    # Bound the contribution globally, then taper it in gaps in the master.
    a = gaussian_filter1d(energy(y), 8)
    b = gaussian_filter1d(energy(out), 8)
    gain = budget * rms(y) / (rms(out) + 1e-15)
    vol = gaussian_filter1d(np.minimum(gain, 1.65 * budget * np.sqrt(a / (b + 1e-16))), 5.)
    out *= curve(vol, len(y))[:, None]
    return out


def render(k: int, x, y, stem, pos, target):
    """Add individual returns, a combined blend (31), or no return (32)."""
    if k not in range(28, 33):
        raise ValueError("Expected a harmonic version from 28 to 32")
    if k in _RETURNS:
        y += _stem_color(stem, pos, y, *_RETURNS[k])
    elif k == 31:
        # All three returns must reference the same unmodified master.
        mix = np.zeros_like(y)
        for settings in _RETURNS.values():
            mix += _stem_color(stem, pos, y, *settings) * .72
        y += mix
        del mix

    body(x, y, .365)
    vocal(x, y, pos, .34, stem("lead"))
    match(y, target)
    drums = stem("drums")
    punch(x, y, pos, k, drums)
    transient(x, y, pos, drums)
    restore_level(x, y, pos)
    match(y, target)
    return y, pos, 2903
