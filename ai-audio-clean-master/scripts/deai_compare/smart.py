"""Shared preflight for the CLI and WebAssembly. No file names or network lookups in decisions."""
from collections import Counter
import math

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from . import dsp, metrics
from .common import SR

NAMES = {84: "Drum Match", 73: "Clean Blend", 101: "Rap Focus"}
_GRID = np.arange(700, 1801) / 10.
_LAGS = 60000. / _GRID
_WINDOW = 20 * SR


def _pulse(audio, upper=False):
    """Estimate periodicity from short, level-normalized stereo onset envelopes."""
    curves = []
    high = signal.butter(3, 250, "highpass", fs=SR, output="sos")
    for start in range(0, len(audio) - 12 * SR + 1, _WINDOW):
        a = audio[start:start + _WINDOW]
        if upper:
            a = signal.sosfilt(high, a, axis=0)
        env = np.sqrt(np.mean(a.reshape(-1, 96) ** 2, axis=1))
        rise = np.maximum(0., env[12:] - env[:-12])
        cap = np.quantile(rise, .998)
        if cap < .0008:
            continue
        x = np.minimum(rise, cap)
        x -= x.mean()
        ac = signal.correlate(x, x, mode="full", method="fft")[len(x)-1:][:4000]
        if ac[0] < 1.e-6:
            continue
        ac = gaussian_filter1d(ac / ac[0], 3.)
        times = np.arange(len(ac))
        curve = sum(weight * np.interp(i * _LAGS, times, ac)
                    for i, weight in enumerate((1., .7, .35, .45), 1)) / 2.5
        if curve.max() >= .03:
            curves.append(curve)
    if not curves:
        return None
    avg = np.mean(curves, axis=0)
    bpm = float(_GRID[avg.argmax()])
    agreeing = sum(int(abs(_GRID[z.argmax()] - bpm) <= 3.) for z in curves)
    return dict(bpm=bpm, strength=round(float(avg.max()), 3), sections=len(curves),
                agreeing=agreeing)


def _resolve(kick, pulses):
    """Preserve a supported kick. Require corroboration for a replacement."""
    active = [p for p in pulses.values() if p and 2 * p["agreeing"] >= p["sections"]]
    strong = [p["bpm"] for p in active if p["strength"] >= .08]
    if not active or not strong:
        return kick, None, "Check tempo", "No consistent pulse across sections."
    values = [p["bpm"] for p in active]
    near = lambda a, b: abs(a - b) <= max(1., .016 * b)
    doubles = [b for b in values if any(near(2 * a, b) for a in values)]
    if doubles:
        upper = max(doubles)
        anchor = next((v for v in strong if near(2 * v, upper)), upper / 2)
        fast = round(2 * anchor, 1)
        choice = anchor if near(kick, anchor) else fast
        return choice, fast if choice == anchor else anchor, "Half-time", "Both pulse rates fit. Check the count."
    support = [v for v in values if near(v, strong[0])]
    if len(support) < 2:
        return kick, strong[0] if not near(kick, strong[0]) else None, "Check tempo", "The other parts do not confirm the drum pulse."
    agreed = round(float(np.median(support)), 1)
    if near(kick, agreed):
        return kick, None, "Consistent", "The kick agrees with the other rhythmic parts."
    return agreed, kick, "Reconciled", "Multiple parts agree on a different pulse from the kick."


def choose_preset(seconds, drum_rate, vocal_rate, bass_db, drum_db):
    """Conservative suggestions. Rates are counts per minute, levels relative to the mix."""
    if seconds < 12:
        return 84, "Short excerpt. Start with the default drum protection."
    if drum_rate < 35 or drum_db < -22:
        return 73, "Sparse or quiet drums. Keep the existing drum balance."
    if (bass_db is not None and bass_db >= -18 and vocal_rate >= 32
            and vocal_rate >= .25 * drum_rate and drum_rate < 205):
        return 101, "Frequent vocal attacks over a bass-led, spacious beat."
    return 84, "Active drums. Preserve the punch and weight of each hit."


def analyze(x, tracks):
    seconds = len(x) / SR
    mix_level = max(1.e-10, float(np.sqrt(np.mean(x*x))))

    def rel(audio):
        return round(20 * math.log10(max(1.e-10, float(np.sqrt(np.mean(audio*audio)))) / mix_level), 2)

    drums = tracks("drums")
    kick = float(dsp.estimate_bpm(x, SR, drums))
    pulses = {"drum_highs": _pulse(drums, True), "mix": _pulse(x)}
    drum_rate = round(len(dsp._stem_attacks(drums, SR)[0]) * 60 / seconds, 1)
    drum_db = rel(drums)
    del drums
    roles = Counter(dsp.individual_stem_role(n) for n in tracks)
    for role in ("synth", "keys", "guitar"):
        if roles[role] == 1:
            pulses[role] = _pulse(tracks(role))
            if pulses[role]:
                break
    bpm, alt, state, note = _resolve(kick, pulses)
    bass_db = rel(tracks("bass")) if roles["bass"] == 1 else None
    lead = tracks("lead")
    # Count in bounded windows to avoid the meter's 150-event limit on long recordings.
    count = sum(len(metrics._lead_events(lead[i:i+_WINDOW]))
                for i in range(0, len(lead), _WINDOW) if len(lead)-i >= SR)
    vocal_rate = round(count * 60 / seconds, 1)
    key, reason = choose_preset(seconds, drum_rate, vocal_rate, bass_db, drum_db)
    from . import detail_choice
    detail = detail_choice.analyze(x, lead, key, drum_rate, vocal_rate)
    return dict(detail=detail, version=key, preset=NAMES[key], reason=reason, bpm=bpm, alternate_bpm=alt,
                tempo_status=state, tempo_note=note, kick_bpm=kick, pulses=pulses,
                drum_attacks_min=drum_rate, vocal_attacks_min=vocal_rate,
                drum_db_relative=drum_db, bass_db_relative=bass_db)


def recommend(source, stems):
    import soundfile as sf
    from . import rap, render
    if not stems:
        raise ValueError("Select a matching stem directory.")
    x, rate = sf.read(source, always_2d=True)
    if rate != SR or x.shape[1] != 2 or len(x) < 2*SR or len(x) % 960 or not np.isfinite(x).all():
        raise ValueError("Use a finite 48 kHz stereo mix of at least two seconds in 20 ms blocks.")
    tracks = render.Stems(stems, len(x), source)
    checks = rap.alignment(x, tracks)
    return dict(analyze(x, tracks), alignment=checks, silent_tail_frames=len(tracks.extra))
