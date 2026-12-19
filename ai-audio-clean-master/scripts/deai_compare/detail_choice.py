"""Conservative rules for choosing an optional Drum Match finish. No song IDs."""

import numpy as np

from .common import SR

OPTIONS = ("off", "adaptive", "natural-highs", "vocal-air")
LABELS = {"off": "Off", "natural-highs": "Natural Highs", "vocal-air": "Vocal Air"}


def choose(version, seconds, drum_rate, vocal_rate, lead, presence, air, rolloff):
    if version != 84:
        return "off", "Detail is reserved for Drum Match. Keep this preset's original sound."
    if seconds < 12 or drum_rate < 60 or vocal_rate < 20 or lead < -15:
        return "off", "Too little sustained vocal or rhythm evidence for a reliable adjustment."
    if presence > -15 or air > -25:
        return "off", "There is already strong high-frequency energy in the mix."
    if air < -42 or presence < -32:
        return "off", "There is too little upper-band information to guide a clean return."
    if rolloff >= 8 and drum_rate >= 260 and lead > -8:
        return (
            "natural-highs",
            "Dense percussion and a steep treble roll-off favor instrument and percussion detail.",
        )
    if rolloff >= 4 and lead > -12:
        return (
            "vocal-air",
            "The vocal comes forward over softer highs. Ease back detail during lead phrases.",
        )
    return "off", "No clear need for additional high-frequency processing."


def analyze(x, voice, version, drum_rate, vocal_rate):
    # Half-second active windows prevent long silences from dominating the estimate.
    def levels(y):
        size = SR // 2
        return np.mean(y[: len(y) // size * size].reshape(-1, 2 * size) ** 2, axis=1)

    bed, vocal = levels(x), levels(voice)
    active = bed > max(1e-12, bed.max() * 0.02)
    ratio = np.percentile(vocal[active] / bed[active], 75) if active.any() else 0.0
    lead = 10 * np.log10(ratio + 1e-12)
    window = np.hanning(8192)[:, None]
    freq = np.fft.rfftfreq(len(window), 1 / SR)
    power = np.zeros_like(freq)
    for start in range(0, len(x) - len(window), SR // 2):
        spectrum = np.fft.rfft(x[start : start + len(window)] * window, axis=0)
        power += (abs(spectrum) ** 2).sum(axis=1)

    def band(lo, hi):
        total = power[(freq >= lo) & (freq < hi)].sum()
        return 10 * np.log10((total + 1e-25) / (power.sum() + 1e-12))

    presence, upper, air = band(4350, 9900), band(9900, 16000), band(16000, 22000)
    rolloff = upper - air
    mode, reason = choose(version, len(x) / SR, drum_rate, vocal_rate, lead, presence, air, rolloff)
    return {
        "mode": mode,
        "name": LABELS[mode],
        "reason": reason,
        "vocal_db": round(float(lead), 2),
        "presence_db": round(float(presence), 2),
        "air_db": round(float(air), 2),
        "rolloff_db": round(float(rolloff), 2),
    }


def resolve(requested, version, suggestion):
    if requested not in OPTIONS:
        raise ValueError("Unknown high frequency detail option")
    mode = suggestion["mode"] if requested == "adaptive" else requested
    if version != 84:
        if requested not in ("off", "adaptive"):
            raise ValueError("Choose Drum Match for Natural Highs or Vocal Air.")
        mode = "off"
    if mode not in LABELS:
        raise ValueError("Invalid recommendation")
    return {
        "requested": requested,
        "mode": mode,
        "name": LABELS[mode],
        "reason": suggestion["reason"]
        if requested == "adaptive" and version == 84
        else "Keep this preset unchanged."
        if mode == "off"
        else "Selected manually.",
        "strength": 0.0 if mode == "off" else 1.0,
    }
