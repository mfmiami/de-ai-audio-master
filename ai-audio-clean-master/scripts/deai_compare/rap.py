"""Rap Focus for manual or opt-in smart selection."""
import json
from pathlib import Path
import time

import numpy as np
from scipy import signal

from . import dsp, render
from .common import SR, window_mean

VERSION = 101


def alignment(x, tracks):
    """Verify both channels near the start, middle and end without keeping all stems."""
    n = len(x)
    span = min(n // 3, 4 * SR)
    regions = [slice(i, i + span) for i in (0, (n - span) // 2, n - span)]
    sums = [np.zeros((span, 2)) for _ in regions]
    for name in tracks:
        audio = tracks[name]
        for total, region in zip(sums, regions):
            total += audio[region]
        del audio
    checks = []
    for total, region in zip(sums, regions):
        for original, bus in zip(x[region].T, total.T):
            scale = np.linalg.norm(original) * np.linalg.norm(bus)
            if scale < 1.e-7:
                continue
            corr = signal.correlate(bus, original, method="fft") / scale
            peak = int(np.argmax(corr))
            checks.append((peak - span + 1, round(float(corr[peak]), 5)))
    if not checks or any(abs(lag) > 1 or value < .2 for lag, value in checks):
        raise ValueError("The stem sum does not line up with this mix. Check the take and start times.")
    return checks


def tempo(x, drums):
    """Prefer a stable snare/hat pulse over a syncopated kick pattern."""
    fallback = dsp.estimate_bpm(x, SR, drums)
    if len(drums) < 12 * SR:
        return fallback
    # Onset contrast in 5 ms bins. Use the same envelope for both channels.
    upper = signal.sosfilt(signal.butter(2, 1800., "highpass", fs=SR, output="sos"),
                           drums, axis=0)
    energy = np.sqrt(window_mean(upper, SR // 200, power=True))
    if energy.max() < 1e-5:
        return fallback
    flux = np.maximum(0., np.diff(energy))
    flux = np.minimum(flux, np.percentile(flux, 99.7))
    if flux.sum() < 1e-6:
        return fallback
    n = 1 << max(18, (4 * len(flux) - 1).bit_length())
    spectrum = np.abs(np.fft.rfft(flux * np.hanning(len(flux)), n))
    start, end = (round(n * bpm / 12000) for bpm in (80., 176.))
    freqs = np.arange(start, end)
    support = spectrum[freqs] + .6 * spectrum[2 * freqs] + .22 * spectrum[4 * freqs]
    best = int(freqs[np.argmax(support)])
    bpm = best * 12000. / n
    # Require consistent phase across both halves. This is a report value only.
    phase = np.exp(2j * np.pi * np.arange(len(flux)) * best / n)
    parts = np.array_split(np.arange(len(flux)), 2)
    coh = [np.dot(flux[p], phase[p]) / (flux[p].sum() + 1e-10) for p in parts]
    if min(abs(c) for c in coh) < .21 or abs(np.angle(coh[0] * np.conj(coh[1]))) > .65:
        return fallback
    return round(bpm, 1)


class RapSession(render.Session):
    def __init__(self, source, stems_dir, bpm):
        super().__init__(source, stems_dir, 120. if bpm is None else bpm)
        self.checks = alignment(self.x, self.stem)
        if bpm is None:
            self.bpm = tempo(self.x, self.stem("drums"))

    def render(self, k):
        if k != VERSION:
            raise ValueError("Unknown rap finish")
        from .rap_mix import process
        return process(self.x, self.stem, self.pos, self.target), self.pos

    def finish_details(self, k):
        from .rap_mix import settings
        return {**settings(), "alignment": self.checks, "profile": "hiphop", "fidelity": "rap"}


def master(source, output, stems, *, profile, varispeed, room, oversample, skip,
           python_lufs, seed, bpm, mode, ranges, also_float32, also_mp3, started, recommendation=None, detail=None):
    from . import mastering

    problem = mastering._check_setup(source, stems, profile, varispeed, room, oversample,
                                     skip, python_lufs, seed, required_profile="hiphop")
    if problem:
        raise ValueError(f"To use Rap Focus, {problem}.")
    directory = Path(output)
    if directory.resolve() == Path(stems).resolve():
        raise ValueError("Keep the output directory separate from the stems")
    if mode not in ("audition", "full"):
        raise ValueError("Use audition or full mode")
    session = RapSession(source, stems, bpm)
    session.recommendation = recommendation
    if detail is not None:
        session.detail = detail
    label = f"{Path(source).stem}-Rap-Focus"
    print(f"Rap Focus, {session.bpm:g} BPM, 0% global varispeed. Rendering the full song.")
    if mode == "full":
        result = mastering._full(session, VERSION, directory, label, also_float32, also_mp3)
    else:
        result = mastering._audition(session, VERSION, directory, label, ranges)
    if recommendation:
        result["recommendation"] = recommendation
    if detail is not None:
        result["detail"] = detail
    result.update(session.finish_details(VERSION))
    result.update(mode=mode, bpm=session.bpm, varispeed_pct=0., no_limiter=True, oversample=8,
                  room_preset="off", lufs_backend="ffmpeg-ebur128",
                  elapsed_s=round(time.time() - started, 1))
    from .smart_import import annotate
    annotate(result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result
