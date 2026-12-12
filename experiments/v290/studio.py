"""48 kHz experimental studio mix (07) and independent refinements (11–19).

The dry mix and the room return stay in floating point until the first print.
Each refinement starts from the decoded 07 print, including its dither.
"""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from deai_master import _engine as dsp

from .common import SR, amp, db, rms, match, local_error, active_bands, powers, printed


def dry_mix(source: Path, stems_dir: Path, bpm: float, target: float) -> np.ndarray:
    """Run the Vocal Dance chain up to the pre-room level match, without printing."""
    x, rate = sf.read(source, dtype="float64", always_2d=True)
    if rate != SR or x.shape[1] != 2:
        raise ValueError("The studio experiment requires a 48 kHz stereo source")
    stems, _, drums = dsp.read_stems_folder(x, SR, stems_dir)
    if any(z.shape != x.shape or not np.isfinite(z).all() for z in (x, *stems.values())):
        raise ValueError("Expected finite, aligned stereo audio")

    kernels = dsp.build_linear_phase_comb_fir(x, SR, max_cut_db=2.8)
    working, _ = dsp.reamp_individual_stems(x, SR, stems, bpm, os_factor=8, protect=True)
    del stems
    dry = dsp.apply_full_mix_cleanup_vocal_dance(
        working, x, SR, kernels, varispeed_pct=0.0, os_factor=8,
        no_limiter=True, seed=2026, section_tonal_matching=True,
        source_aware_treble=True, attack_source=x if drums is None else drums,
        room_preset="off",
    )
    dsp._room_match(dry, SR, target)
    return dry


def _match_sections(y, x):
    """Correct six-second level changes with two-second raised cosine ramps."""
    def levels(z):
        return np.array([rms(z[j:j + 6 * SR]) for j in range(0, len(z), 6 * SR)])

    ratio = (levels(x) + 1e-10) / (levels(y) + 1e-10)
    correction = np.clip(0.9 * 20 * np.log10(ratio), -0.45, 0.45)
    y *= (1 + dsp._room_gain(correction, len(y), SR, seconds=2))[:, None]


def studio(dry, wet, x, drums, pos, target) -> np.ndarray:
    """Scale wet in place to 16% dry RMS and return decoded 24-bit mix 07."""
    dry_level, wet_level = rms(dry), rms(wet)
    if not (0 < dry_level < np.inf and 0 < wet_level < np.inf):
        raise ValueError("Dry mix and room return must have finite, nonzero RMS")
    wet *= 0.16 * dry_level / wet_level
    y = np.asarray(dry) + wet
    _match_sections(y, x)

    # Tame excessive stereo spread first. Then measure the entire stereo image
    # for the mid corrections, so the two passes account for one another.
    taps = (4097, 2049, 1025, 513, 513, 513)
    for channel, caps in (
        ("side", (0, 0, 0.5, 0.65, 1.5, 2.0)),
        ("mid", (0.4, 0.18, 0.24, 0.24, 0.4, 0.55)),
    ):
        analysis = "side" if channel == "side" else "stereo"
        a, b = (dsp._room_power(z, SR, analysis) for z in (x, y))
        for j, cap in enumerate(caps):
            if cap:
                upper = 0 if channel == "side" else cap
                correction = dsp._room_correction(a, b, j, -cap, upper)
                gain = dsp._room_gain(correction, len(y), SR, seconds=2)
                dsp._room_eq(y, SR, dsp._ROOM_BANDS[j], taps[j], gain, channel)

    _match_sections(y, x)
    protected = y.copy()
    dsp._preserve_mix_attacks(protected, x, SR, pos, drums)
    protected -= y
    protected *= 0.72
    y += protected
    del protected
    match(y, target)
    if dsp._true_peak_db(y, 8) > -1.1:
        raise ValueError("Studio mix exceeds the -1.1 dBTP headroom limit")
    return printed(y, 2026)


def guard(length, events, weights, hold_ms, release_ms):
    """Stereo-linked attack protection with raised cosine attack and release."""
    attack, early, hold, release = (
        round(SR * t / 1000) for t in (5, 2, hold_ms, release_ms)
    )
    shape = np.r_[
        np.sin(np.linspace(0, np.pi / 2, attack)) ** 2,
        np.ones(early + hold),
        np.cos(np.linspace(0, np.pi / 2, release)) ** 2,
    ]
    env = np.zeros(length)
    for event, weight in zip(events, weights, strict=True):
        start = event - attack - early
        a, b = max(start, 0), min(start + len(shape), length)
        if b > a:
            np.maximum(env[a:b], shape[a - start:b - start] * weight, out=env[a:b])
    return env


def vocal_events(lead, pos):
    """Map lead consonants to the mix grid without triggering on cymbals."""
    sos = signal.butter(4, (4000, 10000), fs=SR, btype="bandpass", output="sos")
    # Use 50 ms overlap on both sides of each four-second analysis block.
    high = np.empty_like(lead, dtype=np.float32)
    for j in range(0, len(lead), 4 * SR):
        end = min(j + 4 * SR, len(lead))
        left = max(j - SR // 20, 0)
        z = signal.sosfiltfilt(sos, lead[left:end + SR // 20], axis=0)
        high[j:end] = z[j - left:end - left]
    events, weights = dsp._stem_attacks(high, SR)
    return np.searchsorted(pos, events), np.minimum(1.0, weights * 1.5)


def _correct_width(x, y):
    """Reduce excess treble side energy to within 1.5 percentage points, if possible."""
    a, original = powers(x)
    _, processed = powers(y)
    use = active_bands(a, len(x))
    for j in (4, 5):
        edge = dsp._ROOM_BANDS[j]
        p = np.clip(processed[:, j], 1e-5, 1 - 1e-5)
        limit = np.minimum(p, original[:, j] + 0.015)
        ratio = np.clip(db((limit / (1 - limit)) / (p / (1 - p))), -2.0, 0.0)
        ratio = np.where(use[:, j] & (p > limit), ratio, 0.0)
        norm = np.clip(-db(1 - p + p * 10 ** (ratio / 10)), 0.0, 0.25)
        for channel, change in (("mid", norm), ("side", ratio + norm)):
            gain = dsp._room_gain(change, len(y), SR, seconds=2)
            dsp._room_eq(y, SR, edge, 513, gain, channel)


def _linked_compression(x):
    """Use the same gain in both channels and begin each band at unity."""
    def band(z, hz, ratio, cap, percentile):
        power = (z ** 2).mean(axis=1)
        detector = signal.butter(2, hz, fs=SR, output="sos")
        env = np.sqrt(np.maximum(signal.sosfilt(detector, power), 1e-12))
        threshold = float(np.percentile(env, percentile)) + 1e-6
        floor = 10 ** (-cap / 20)
        raw = np.clip(np.maximum(env / threshold, 1.0) ** (1 / ratio - 1), floor, 1.0)
        filt = signal.butter(2, hz * 1.6, fs=SR, output="sos")
        gain, _ = signal.sosfilt(filt, raw, zi=signal.sosfilt_zi(filt))
        return z * np.clip(gain, floor, 1.0)[:, None]

    low = signal.butter(4, 185, fs=SR, btype="low", output="sos")
    high = signal.butter(4, 3400, fs=SR, btype="high", output="sos")
    lo = signal.sosfiltfilt(low, x, axis=0)
    hi = signal.sosfiltfilt(high, x, axis=0)
    result = band(lo, 5.5, 1.25, 0.55, 76)
    result += band(x - lo - hi, 8.5, 1.48, 0.95, 68)
    result += band(hi, 12, 1.48, 0.95, 72)
    return result


def _parallel_compress(y, drums, pos, vocal, blend, depth):
    compressed = _linked_compression(y)
    if depth:
        loc, strength = dsp._stem_attacks(drums, SR)
        mask = guard(len(y), np.searchsorted(pos, loc), np.minimum(strength * 1.6, 1.0), 20, 54)
        np.maximum(mask, guard(len(y), *vocal, 22, 45), out=mask)
    for j in range(0, len(y), SR):
        sl = slice(j, j + SR)
        mix = blend * (1.0 - depth * mask[sl, None]) if depth else blend
        y[sl] += mix * (compressed[sl] - y[sl])


def _restore(x, y, pos, drums, vocal):
    """Smooth local level errors before correcting individual drum peaks."""
    centers, err, use = local_error(x, y, pos)
    if len(centers) >= 2:
        gated = np.where(use, np.clip(0.70 * err, -0.30, 0.30), 0.0)
        base = gaussian_filter1d(gated, 1.7, mode="nearest")
        curve = PchipInterpolator(centers, base, extrapolate=False)
        for j in range(0, len(y), SR):
            idx = np.clip(np.arange(j, min(len(y), j + SR)), centers[0], centers[-1])
            y[j:j + SR] *= amp(curve(idx))[:, None]

    loc, strength = dsp._stem_attacks(drums, SR)
    mapped = np.searchsorted(pos, loc)
    valid = (
        (loc > SR * 0.008) & (mapped > SR * 0.008)
        & (loc < len(x) - SR * 0.041) & (mapped < len(y) - SR * 0.041)
    )
    loc, mapped, strength = loc[valid], mapped[valid], strength[valid]
    if not len(mapped):
        return

    def peak(z, i):
        return np.max(np.abs(z[i - SR // 500:i + SR // 50]))

    offsets = np.zeros(len(mapped))
    for index, (i, j, weight) in enumerate(zip(loc, mapped, strength, strict=True)):
        a, b = peak(x, i), peak(y, j)
        if min(a, b) >= 0.005:
            residual = 20 * np.log10(a / b)
            correction = np.sign(residual) * max(abs(residual) - 0.018, 0) * (0.56 + 0.29 * weight)
            offsets[index] = np.clip(correction, -0.34, 0.34)
    envelope = dsp._room_envelope(len(y), SR, mapped, np.maximum(offsets, 0.0))
    envelope -= dsp._room_envelope(len(y), SR, mapped, np.maximum(-offsets, 0.0))
    if vocal is not None:
        # Cancel the fast drum correction in the consonant band during overlaps.
        mask = guard(len(y), *vocal, 26, 34)
        dsp._room_eq(y, SR, (4000, 10000), 513, amp(-mask * envelope) - 1, "stereo")
    y *= amp(envelope)[:, None]


def optimize(k: int, y, x, drums, lead, pos, target) -> np.ndarray:
    """Apply stage k to a writable copy of 07 and return the decoded 24-bit print."""
    if k not in range(11, 20):
        raise ValueError("Expected a studio refinement from 11 to 19")
    # 11–13 isolate width, compression and dynamics. 14 combines them.
    # 15–19 vary compression depth and protection on the same 07 source.
    blend = {12: 0.30, 14: 0.30, 16: 0.15, 17: 0.30, 18: 0.30, 19: 0.225}.get(k, 0.0)
    depth = {18: 1.0, 19: 0.5}.get(k, 0.0)
    vocal = vocal_events(lead, pos) if k in (17, 18, 19) else None
    if k not in (12, 13):
        _correct_width(x, y)
    if blend:
        _parallel_compress(y, drums, pos, vocal, blend, depth)
        match(y, target)
    if k >= 13:
        _restore(x, y, pos, drums, vocal if k in (17, 19) else None)
    match(y, target)
    if dsp._true_peak_db(y, 8) >= -1.2:
        y = dsp.transparent_oversampled_ceiling(y, SR, ceiling_db=-1.6, knee_db=2.2, os_factor=8)
        peak = dsp._true_peak_db(y, 8)
        if peak > -1.2:
            y *= amp(-1.2 - peak)
    return printed(y, 2901)
