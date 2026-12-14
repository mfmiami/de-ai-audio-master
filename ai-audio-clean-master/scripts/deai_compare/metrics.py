"""Full-mix measurements for aligned 48 kHz stereo comparisons.

The stems locate events. Levels always come from the original and decoded
mixes. Errors are absolute dB except for signed mono change, correlation
and side-power share differences in percentage points. Empty sets give None.
"""

import numpy as np
from scipy import signal

from . import dsp
from .common import SR, active_bands, local_error, powers

_HOP = SR // 200  # 5 ms
_VOICE = signal.butter(4, (4000, 10000), fs=SR, btype="bandpass", output="sos")


def _percentile(values, q):
    return float(np.percentile(np.abs(values), q)) if values.size else None


def _drum_errors(x, y, drums, pos):
    """Compare peaks from 2 ms before through 20 ms after strong drum hits."""
    starts = np.arange(0, len(drums), _HOP)
    peak = np.maximum.reduceat(np.abs(drums).max(axis=1), starts).astype(np.float32)
    history = np.convolve(np.pad(peak, (8, 0)), np.ones(8) / 8, "valid")[:-1]
    rise = 20 * np.log10((peak + 1e-5) / (history + 1e-5))
    idx = signal.find_peaks(rise, height=6, distance=24)[0]
    idx = idx[(peak[idx] > np.percentile(peak, 70)) & (idx > 12) & (idx < len(starts) - 12)]
    rank = rise[idx] * np.sqrt(peak[idx])
    events = starts[idx[np.argsort(rank)[-200:]]]
    mapped = np.searchsorted(pos, events)
    before, after = SR // 500, SR // 50
    valid = (mapped >= before) & (mapped + after <= len(y))

    def levels(mix, indices):
        peaks = [np.max(np.abs(mix[i - before:i + after])) for i in indices[valid]]
        return 20 * np.log10(np.asarray(peaks) + 1e-12)

    errors = levels(y, mapped) - levels(x, events)
    return dict(hits=int(errors.size), drum50=_percentile(errors, 50),
                drum90=_percentile(errors, 90))


def _lead_events(lead):
    """Look for a 6 dB rise from the previous 30 ms to the next 20 ms."""
    energy = np.empty(len(lead) // _HOP)
    if energy.size < 10:
        return np.empty(0, dtype=int)
    # Pad each block with real audio to keep filter boundaries away from events.
    for start in range(0, energy.size * _HOP, 3 * SR):
        end = min(start + 3 * SR, energy.size * _HOP)
        left = max(0, start - SR // 20)
        z = signal.sosfiltfilt(_VOICE, lead[left:end + SR // 20], axis=0)
        frames = z[start - left:end - left].reshape(-1, _HOP * 2)
        energy[start // _HOP:end // _HOP] = np.mean(frames ** 2, axis=1)
    future = np.correlate(energy, np.ones(4) / 4, mode="valid")[6:]
    past = np.correlate(energy, np.ones(6) / 6, mode="valid")[:len(future)]
    rise = 10 * np.log10((future + 1e-12) / (past + 1e-12))
    rank = np.where(future >= np.quantile(future, .75), rise * future ** .25, 0)
    idx = signal.find_peaks(rank, distance=24)[0]
    idx = idx[(rise[idx] >= 6) & (idx > 30) & (idx < len(future) - 44)]
    return (np.sort(idx[np.argsort(rank[idx])[-150:]]) + 6) * _HOP


def _voice_levels(mix, events):
    """Stereo 4–10 kHz power at 0–25 ms, 25–75 ms and 75–125 ms."""
    out = np.empty((len(events), 3))
    for row, i in zip(out, events):
        z = signal.sosfiltfilt(_VOICE, mix[i - 10 * _HOP:i + 35 * _HOP], axis=0)
        row[0] = np.mean(z[10 * _HOP:15 * _HOP] ** 2)
        row[1] = np.mean(z[15 * _HOP:25 * _HOP] ** 2)
        row[2] = np.mean(z[25 * _HOP:35 * _HOP] ** 2)
    return 10 * np.log10(out + 1e-12)


def _attack_shape(x, y, drum_times, pos):
    """Energy and crest error over the first 25 ms of active drum attacks.

    A master can match the tallest peak and still change the body of the hit.
    Keep the full stem event set here, separate from _drum_errors' top 200.
    """
    width = SR // 40
    src = drum_times[(drum_times > SR // 10) & (drum_times < len(x) - SR // 10)]
    dst = np.searchsorted(pos, src)
    valid = dst + width <= len(y)

    def levels(audio, times):
        energy = np.empty((len(times), 2))
        for row, i in zip(energy, times, strict=True):
            block = audio[i:i + width]
            row[:] = np.mean(block ** 2), np.max(abs(block)) ** 2
        return 10 * np.log10(energy + 1e-20)

    original = levels(x, src[valid])
    master = levels(y, dst[valid])
    active = original[:, 0] > -38.
    rms, peak = (master[active] - original[active]).T
    return dict(active_hits_25ms=len(rms), rms25_p90=_percentile(rms, 90),
                crest25_p90=_percentile(peak - rms, 90))


def _voice_errors(x, y, drum_times, lead, pos):
    events = _lead_events(lead)
    mapped = np.searchsorted(pos, events)
    valid = (mapped >= 10 * _HOP) & (mapped + 35 * _HOP <= len(y))
    events, mapped = events[valid], mapped[valid]

    # Coincidence uses all drum attacks, independently of the peak-error subset.
    near = (np.searchsorted(drum_times, events + 5 * _HOP, side="right")
            > np.searchsorted(drum_times, events - 5 * _HOP))
    ref = _voice_levels(x, events)
    delta = _voice_levels(y, mapped) - ref
    audible = (ref[:, 0] > -55) & (ref[:, 1] > -65)
    overlap = near & audible
    tail = overlap & (ref[:, 2] > -65)
    contrast = delta[:, 0] - delta[:, 1]
    recovery = delta[:, 2] - delta[:, 1]

    def p90(values):
        result = _percentile(values, 90)
        return round(result, 4) if result is not None else None

    return dict(vocal_events=len(events), drum_events=len(drum_times),
                overlaps=int(near.sum()), active_overlaps=int(overlap.sum()),
                recovery_events=int(tail.sum()), onset=p90(delta[overlap, 0]),
                contrast=p90(contrast[overlap]), recovery=p90(recovery[tail]),
                other_contrast=p90(contrast[~near & audible]))


def _spectral(x, y):
    # A full Welch window is needed. Silence, one-sided signals and perfect
    # cancellation may leave correlation or mono loss undefined.
    if len(x) < 16384:
        return dict(lr=None, mono_db=None, spectral_qa=None)
    with np.errstate(divide="ignore", invalid="ignore"):
        qa = dsp.spectral_qa(x, y, SR, 20000)
    for key, value in qa.items():
        if not isinstance(value, dict) and not np.isfinite(value):
            qa[key] = None
    a, b = qa["orig_mono_db"], qa["proc_mono_db"]
    return dict(lr=qa["proc_lr_corr"],
                mono_db=None if a is None or b is None else round(b - a, 3),
                spectral_qa=qa)


def measure(x, y, drums, lead, pos):
    """Compare equally long stereo arrays. pos[i] is the source frame of y[i].

    Tone and side power use six-second sections. Local level and event
    windows are aligned using the supplied map. Vocal overlap measurements
    report 90th-percentile errors for attacks within 25 ms of a drum hit.
    """
    n = len(x)
    if n == 0 or any(z.shape != (n, 2) for z in (x, y, drums, lead)):
        raise ValueError("Expected four nonempty stereo arrays of equal length")
    if any(not np.isfinite(z).all() for z in (x, y, drums, lead)):
        raise ValueError("Audio must contain finite samples")
    if (pos.shape != (n,) or not np.isfinite(pos).all() or pos[0] < 0
            or pos[-1] > n - 1 or np.any(pos[1:] < pos[:-1])):
        raise ValueError("Expected a monotonic, in-range source frame for each output frame")

    a, b = dsp._room_power(x, SR), dsp._room_power(y, SR)
    total = a.sum(axis=1, keepdims=True)
    active = (a[:, :6] > total * 1e-4) & (total > total.max() * .001)
    delta = 10 * np.log10((b[:, :6] + 1e-20) / (a[:, :6] + 1e-20))
    tone = float(np.abs(delta[active]).mean()) if active.any() else None

    energy, before = powers(x)
    _, after = powers(y)
    good = active_bands(energy, n)
    width = [_percentile(100 * (after - before)[good[:, j], j], 95) for j in (4, 5)]
    level = None
    if n > 2 * (SR // 5) and np.any(x) and np.any(y):
        _, error, use = local_error(x, y, pos)
        level = _percentile(error[use], 95)

    drum_times, _ = dsp._stem_attacks(drums, SR)
    return dict(tone=tone, width_p95_pp=width, rms400_p95=level,
                **_drum_errors(x, y, drums, pos),
                **_attack_shape(x, y, drum_times, pos),
                **_voice_errors(x, y, drum_times, lead, pos),
                **_spectral(x, y))
