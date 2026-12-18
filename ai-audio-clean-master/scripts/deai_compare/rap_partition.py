"""Memory-bounded, stereo four-way Wiener partition for Rap Focus.

The 2048-sample Hann analysis, 256-sample hop and 3 x 5 mask smoothing
follow the existing hip-hop profile. Input buffers become output buffers
only after their last required analysis window has been copied.
"""
import numpy as np
from scipy import fft, signal

from . import dsp
from .common import SR

_HOP = 256
_FFT = 8 * _HOP
# Two frames of mask context plus four hops for each of the analysis and synthesis windows.
_HALO = 10 * _HOP
_WINDOW = signal.windows.hann(_FFT, sym=False)
_RAMP = np.clip((np.linspace(0., SR / 2., _FFT // 2 + 1) - 85.) / 65., 0., 1.)[:, None]
_BOX = np.ones((3, 5)) / 15.


def _spectrum(audio):
    """Zero-extended STFT with the same scaling as scipy.signal.stft."""
    n = (len(audio) + _HOP - 1) // _HOP
    padded = np.pad(audio, (_FFT // 2, _FFT // 2 + n * _HOP - len(audio)))
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n + 1, _FFT), strides=(_HOP * padded.itemsize, padded.itemsize),
        writeable=False)
    return (fft.rfft(frames * _WINDOW) / _WINDOW.sum()).T


def _synthesize(spec):
    """Overlap-add from the oldest contributing frame to the newest, in hop-sized columns."""
    frames = fft.irfft(spec.T) * _WINDOW.sum()
    frames *= _WINDOW
    m = len(frames)
    audio = np.zeros((m + 7, _HOP))
    norm = np.zeros_like(audio)
    for step in range(7, -1, -1):
        dst = slice(step, m + step)
        src = slice(step * _HOP, (step + 1) * _HOP)
        audio[dst] += frames[:, src]
        norm[dst] += _WINDOW[src] ** 2
    return (audio[4:-4] / norm[4:-4]).ravel()


def _masks(stems):
    powers = [np.abs(_spectrum(value)) ** 2.4 for value in stems]
    total = sum(powers) + 1.e-12
    masks = [signal.convolve2d(p / total, _BOX, mode="same") for p in powers]
    del powers, total
    scale = sum(masks) + 1.e-12
    for m in masks:
        m /= scale
    # Send sub energy to the kick and bass, keeping their relative contributions.
    sub = masks[0] * (1. - _RAMP) + masks[3] * (1. - _RAMP)
    masks[0] *= _RAMP
    masks[3] *= _RAMP
    drums = masks[1] / (masks[1] + masks[2] + 1.e-12)
    masks[1] += sub * drums
    masks[2] += sub * (1. - drums)
    return masks


def _buses(x, stems):
    groups = [np.zeros_like(x) for _ in range(4)]
    for name in stems:
        role = dsp.individual_stem_role(name)
        index = {"lead": 0, "backing": 0, "drums": 1, "percussion": 1, "bass": 2}.get(role, 3)
        groups[index] += stems[name]
    return groups


def partition(x, stems, tick=None, *, hops=256):
    """Use at most four full-size stem buses and a fixed amount of FFT storage."""
    if hops < 10:
        raise ValueError("Use at least ten hops for mask context")
    buses = _buses(x, stems)
    width = hops * _HOP
    for ch in range(2):
        previous = [np.empty(0) for _ in buses]
        for start in range(0, len(x), width):
            stop = min(len(x), start + width)
            a, b = max(0, start - _HALO), min(len(x), stop + _HALO)
            ctx = [np.concatenate((prev, bus[start:b, ch])) for prev, bus in zip(previous, buses)]
            previous = [bus[stop - _HALO:stop, ch].copy() for bus in buses]
            mix = _spectrum(x[a:b, ch])
            masks = _masks(ctx)
            for bus, mask in zip(buses, masks):
                bus[start:stop, ch] = _synthesize(mask * mix)[start - a:stop - a]
            del ctx, mix, masks, mask
            if tick is not None and (start // width) % 10 == 0:
                tick(12 + int(15 * (ch + stop / len(x))), "Separating vocals, drums, bass and instruments")
    return buses


def reamp(x, stems, tick=None):
    """Process the four buses in order. Release each large array as soon as possible."""
    buses = partition(x, stems, tick)
    result = np.zeros_like(x)
    for i, (name, chain, reference) in enumerate((
        ("vocals", dsp.hiphop_vocal_chain, -5.),
        ("drums", dsp.hiphop_drum_chain, -3.5),
        ("bass", dsp.hiphop_bass_chain, -9.),
        ("instruments", dsp.hiphop_melodic_sample_chain, -11.5),
    )):
        if tick is not None:
            tick(42 + 4 * i, f"Processing {name}")
        source = buses.pop(0)
        if np.std(source) > 1.e-6:
            scale = dsp.adaptive_stem_scale(source, x, ref_rel_db=reference)
            out = chain(source, SR, os_factor=8, scale=scale)
            out *= np.sqrt(np.mean(source ** 2)) / (np.sqrt(np.mean(out ** 2)) + 1.e-12)
            result += out
            del out
        else:
            result += source
        del source
    return result
