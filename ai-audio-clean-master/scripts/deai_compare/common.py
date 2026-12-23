"""Shared helpers for the 48 kHz Vocal Dance comparison scripts."""
import io
import math
import re
import subprocess

import numpy as np
import soundfile as sf
from scipy import signal

from . import dsp

SR = 48000
SEED = 2026


class HeadroomError(ValueError):
    """A finite intermediate signal needs more room before 24-bit conversion."""


def window_mean(audio, hop, *, power=False):
    """Measure complete windows plus the actual samples in a short final window."""
    n, tail = divmod(len(audio), hop)
    width = hop if audio.ndim == 1 else hop * audio.shape[1]
    blocks = audio[:n * hop].reshape(n, width)
    means = (blocks ** 2 if power else blocks).mean(axis=1)
    if tail:
        rest = audio[-tail:]
        means = np.append(means, (rest ** 2 if power else rest).mean())
    return means


def window_centers(pos, hop):
    centers = np.minimum(np.arange(0, len(pos), hop) + hop // 2, len(pos) - 1)
    return pos[centers] / hop - .5


def amp(d):
    return np.power(10., d / 20.)


def db(p):
    return 10 * np.log10(p + 1e-20)


def rms(a):
    return np.sqrt(np.mean(a * a))


def positions(n):
    """Recreate the stock 0% Vocal Dance time map without resampling silence."""
    rng = np.random.default_rng(SEED + 5145)
    knots = rng.uniform(-.0009, .0009, size=max(12, round(n / SR * .22) + 2))
    knots -= knots.mean()
    rates = np.interp(np.arange(n, dtype=float), np.linspace(0., n - 1, len(knots)), knots)
    length = min(int(SR * 1.2), max(3, n // 4))
    rates = signal.convolve(rates, np.ones(length) / length, mode="same")
    rates -= rates.mean()
    return np.clip(np.cumsum(1. + rates) - 1., 0., n - 1.001)


def powers(z):
    mid = dsp._room_power(z, SR, "mid")
    side = dsp._room_power(z, SR, "side")
    return mid + side, side / (mid + side + 1e-20)


def active_bands(a, n):
    total = a[:, :6].sum(axis=1, keepdims=True)
    use = (total > total.max() * 1e-3) & (a > total * 10**(-36 / 10))
    use[:, 6:] = False
    if n % (6 * SR):
        use[-1] = False
    return use


def _roll_rms(z, centers):
    energy = np.empty(len(z) + 1)
    energy[0] = 0.
    for i in range(0, len(z), SR):
        block = z[i:i + SR]
        energy[i + 1:i + 1 + len(block)] = (block * block).mean(axis=1)
    np.cumsum(energy, out=energy)
    start = np.maximum(0, centers - SR // 5)
    end = np.minimum(len(z), centers + SR // 5)
    return db(np.maximum((energy[end] - energy[start]) / (end - start), 0))


def local_error(x, y, pos):
    """Compare 400 ms windows at corresponding musical positions."""
    centers = np.arange(SR // 5, len(y) - SR // 5, SR // 10)
    original = _roll_rms(x, np.rint(pos[centers]).astype(int))
    processed = _roll_rms(y, centers)
    use = (original > original.max() - 30) & (processed > processed.max() - 30)
    return centers, original - processed, use


def meter(audio):
    """Include the last partial 100 ms block in true peak only."""
    # FFmpeg emits R128 metadata every 100 ms. Flush trailing samples with
    # silence, but keep loudness and range from the final unpadded block.
    pad = -len(audio) % (SR // 10)
    flush = f"apad=pad_len={pad}," if pad else ""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SR),
        "-ac", "2", "-i", "pipe:0", "-af",
        flush + "ebur128=metadata=1:peak=true,ametadata=print:file=-", "-f", "null", "-",
    ]
    result = subprocess.run(cmd, input=audio.astype("<f4").tobytes(),
                            stdout=subprocess.PIPE, check=True)
    def reading(name, index):
        values = re.findall(rb"lavfi\.r128\." + name + rb"=([^\s]+)", result.stdout)
        if len(values) < abs(index):
            raise ValueError("FFmpeg did not return complete EBU R128 measurements")
        return float(values[index])

    last_full = -2 if pad else -1
    peak = reading(b"true_peak", -1)
    loudness = reading(b"I", last_full)
    lra = reading(b"LRA", last_full)
    if peak <= 0 or loudness <= -70 or not all(map(math.isfinite, (peak, loudness, lra))):
        raise ValueError("No measurable program loudness")
    return dict(lufs=loudness, lra=lra, dbtp=20 * math.log10(peak))


def match(y, target_lufs):
    gain = target_lufs - meter(y)["lufs"]
    if not math.isfinite(gain) or abs(gain) > 6:
        raise ValueError("Unexpected loudness difference from the reference")
    y *= amp(gain)
    return gain


def print_wav(file, y, seed):
    """Use the same two TPDF streams as the engine with one second of scratch space."""
    a, b = np.random.default_rng(seed), np.random.default_rng(seed)
    b.bit_generator.advance(y.size)
    with sf.SoundFile(file, "w", samplerate=SR, channels=2, format="WAV", subtype="PCM_24") as f:
        for start in range(0, len(y), SR):
            v = y[start:start + SR]
            if not np.isfinite(v).all():
                raise ValueError("Non-finite audio before dither")
            if np.max(np.abs(v)) >= 1. - 2**-22:
                raise HeadroomError("Insufficient headroom for dither")
            dither = (a.uniform(-1, 1, v.shape) + b.uniform(-1, 1, v.shape)) * (.5 / 2**23)
            f.write(v + dither)


def printed(y, seed):
    """Preserve the intermediate 24-bit rounding in the original listening experiments."""
    with io.BytesIO() as data:
        print_wav(data, y, seed)
        data.seek(0)
        return sf.read(data)[0]
