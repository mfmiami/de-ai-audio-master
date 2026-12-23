"""Stereo-linked drum recovery, reference-guided balance and musical overtones."""

from functools import cached_property, lru_cache

import numpy as np
from scipy import fft, signal
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.ndimage import maximum_filter1d, median_filter

from . import common, contour, dsp, fidelity, harmonics, metrics, studio
from .common import SR, amp, db


def levels(x, t):
    return 10 * np.log10(1.0e-20 + np.array([np.mean(x[i : i + 1200] ** 2) for i in t]))


def compensate(t, y, low):
    # Correct the short-term change in body level between hits, leaving crests alone.
    mid, err, active = common.local_error(t.ref, y, t.s.pos)
    guard = studio.guard(t.n, t.dst, np.ones(len(t.dst)), 26, 19)
    high = max(0.0, np.median(np.abs(err[active]))) if active.any() else 0.0
    delta = np.where(active, np.clip(err * 0.86, -0.24, 0.24), 0.0)
    curve = np.interp(np.arange(t.n), mid, delta)
    y += low * (amp(curve * (1.0 - guard)) - 1.0)[:, None]
    t.meta["sustain"] = {"maximum": float(np.max(abs(delta))), "median": float(high)}


def restore_syllables(t, y, amount):
    # Preserve the onset, body and release of each lead consonant relative to the source.
    e = t.vowels
    dest = np.searchsorted(t.s.pos, e)
    valid = (dest > 2400) & (dest < t.n - 8400)
    events = e[valid]
    dest = dest[valid]
    if not len(events):
        return
    xlev = metrics._voice_levels(t.ref, events)
    delta = xlev - metrics._voice_levels(y, dest)
    audible = (xlev[:, 0] > -55) & (xlev[:, 1] > -65)
    offset = np.array([-9, -3, 0, 22, 28, 72, 78, 118, 128, 141]) * 48
    weight = np.zeros(t.n)
    for src, start, gain, active in zip(events, dest, delta, audible):
        if not active:
            continue
        near = np.any(abs(t.src - src) < 1200)
        a, b, c = np.clip(gain * amount * (1 if near else 0.77), -0.42, 0.42)
        vals = np.array([0.0, 0.45 * a, a, a, b, b, c, c, 0.43 * c, 0.0])
        use = np.arange(offset[0], offset[-1] + 1)
        idx = np.searchsorted(offset[1:], use)
        f = (use - offset[idx]) / (offset[idx + 1] - offset[idx])
        change = vals[idx] + (vals[idx + 1] - vals[idx]) * (0.5 - 0.5 * np.cos(np.pi * f))
        target = weight[start + offset[0] : start + offset[-1] + 1]
        np.copyto(target, change, where=abs(change) > abs(target))
    dsp._room_eq(y, SR, (4000, 10000), 257, amp(weight) - 1.0, "stereo")
    t.meta["consonant_cap_db"] = float(np.max(abs(weight)))


def restore_image(t, y):
    # Compare only active upper bands. Preserve the total power as side share changes.
    energy, orig = common.powers(t.ref)
    _, post = common.powers(y)
    active = common.active_bands(energy, t.n)
    for j in (4, 5):
        a, b = (np.clip(z[:, j], 0.0001, 0.9999) for z in (orig, post))
        rel = 0.79 * db(a * (1 - b) / (b * (1 - a)))
        side = np.where(active[:, j], np.clip(rel, -0.55, 0.55), 0.0)
        mid = -db(1 - b + b * 10 ** (side / 10))
        for mode, move in (("mid", mid), ("side", side + mid)):
            dsp._room_eq(
                y, SR, dsp._ROOM_BANDS[j], 513, dsp._room_gain(move, t.n, SR, seconds=2), mode
            )


@lru_cache(maxsize=2000)
def fade(n, ramp):
    r = min(n // 3, ramp)
    t = np.sin(np.linspace(0, np.pi / 2, r)) ** 2
    return np.r_[t, np.ones(n - 2 * r), t[::-1]]


def move(y, band, power, amount, cap, ramp):
    # Solve the power of linked band correction including its two tapered edges.
    if len(y) < 120:
        return 0.0
    b = band * fade(len(y), ramp)[:, None]
    desired = (power - np.sum(y * y)) * amount
    a = np.sum(b * b)
    c = np.sum(y * b)
    if a < 1e-10 or c < 0.07 * np.sum(y * y):
        return 0.0
    gain = desired / (c + np.sqrt(max(0.0, c * c + a * desired)))
    gain = np.clip(gain, 10 ** (-cap / 20) - 1, 10 ** (cap / 20) - 1)
    y += gain * b
    return 20 * np.log10(gain + 1.0)


# RT60 in s, predelay ms, passband and deterministic impulse seed
BUSES = {
    "lead": (0.72, 37, 340, 9400, 824),
    "backing": (0.83, 40, 420, 8750, 825),
    "rhythm": (0.223, 18, 325, 9550, 923),
    "music": (0.36, 15, 285, 10600, 929),
}


def grouped(s):
    sends = {"lead": 0.065, "backing": 0.105, "drums": 0.105, "percussion": 0.145, "bass": 0.0}
    wet = np.zeros_like(s.x)
    for role, settings in BUSES.items():
        bus = np.zeros_like(wet)
        for name in s.stem:
            tag = dsp.individual_stem_role(name)
            group = (
                tag
                if tag in ("lead", "backing")
                else "rhythm"
                if tag in ("drums", "percussion")
                else "music"
            )
            if role == group and tag != "bass":
                bus += sends.get(tag, 0.068) * s.stem[name]
        if not bus.any():
            continue
        decay, delay, hp, lp, seed = settings
        ir = dsp.make_diffused_stereo_ir(SR, decay, delay, hp, lp, seed)
        tail = dsp.apply_stereo_ir(bus, ir, wet=1.0) - bus
        filt = signal.butter(3, (hp, lp), fs=SR, btype="bandpass", output="sos")
        wet += signal.sosfiltfilt(filt, tail, axis=0)
        del bus, tail
    for ch in range(2):
        wet[:, ch] = dsp.lanczos_resample_variable(wet[:, ch], s.pos, a_lz=8)
    times, strength = dsp._stem_attacks(s.stem("drums"), SR)
    pos = np.searchsorted(s.pos, times)
    use = pos < len(wet)
    dsp._apply_attack_envelope(wet, pos[use], -8 * strength[use], SR)
    return dsp.apply_edge_fade(wet, SR, ms=35)


def section_blend(s, dry, aligned):
    # Use a level and vocal-activity measure across overlapping 6s windows.
    # A single envelope scales the three-band processing delta before the room send.
    ref = contour.guide(s.x, s.pos)
    voice = contour.guide(s.stem("lead"), s.pos)

    def avg(z):
        return smooth(z, 300, mode="nearest", truncate=2.0)

    bed = avg(ref)
    vocal = np.sqrt(avg(voice) / (bed + 1.0e-14))
    db = 10 * np.log10(bed + 1.0e-14)
    active = db > db.max() - 32
    relative = (db - np.median(db[active])) / 8.0
    # Keep the direct sound closer to the source during exposed vocals.
    curve = np.clip(0.77 + 0.24 * relative - 0.32 * vocal, 0.40, 0.96)
    ratio = contour.curve(curve, len(s.x))
    wet_dry = fidelity._three_band(aligned, dry)
    for start in range(0, len(s.x), 4 * SR):
        sl = slice(start, start + 4 * SR)
        wet_dry[sl] = aligned[sl] + ratio[sl, None] * (wet_dry[sl] - aligned[sl])

    return wet_dry


sources = {
    17: (
        ("keys", "guitar", "synth", "strings", "brass", "other"),
        (260, 4750),
        1.18,
        0.12,
        (700, 10600),
    ),
    18: (("drums", "percussion"), (2750, 9550), 1.13, 0.115, (6850, 19000)),
}


def get_color(t, k):
    roles, guide, drive, even, final = sources[k]
    z = np.zeros_like(t.ctrl)
    for name in t.s.stem:
        if dsp.individual_stem_role(name) in roles:
            z += t.s.stem[name]
    z = harmonics._bandpass(z, guide)
    if not z.any():
        return z
    y = harmonics._distortion(z, drive, even)
    del z
    y = harmonics._bandpass(y, final)
    for c in range(2):
        y[:, c] = dsp.lanczos_resample_variable(y[:, c], t.s.pos, a_lz=12)
    return y


def envelope(z, sigma):
    return smooth(contour.energy(z), sigma, mode="nearest")


def blend(x, c, guard, edges, amount):
    # Keep the local envelope of the music, replacing some energy with overtones of the actual instruments.
    power = lambda z: envelope(z, 6.0)
    direct = fidelity._band(x, edges, 513)
    c = fidelity._band(c, edges, 513)
    a, b = power(direct), power(c)
    g = np.minimum(3.6 * np.sqrt(a.mean() / (b.mean() + 1.0e-20)), np.sqrt(a / (b + 1.0e-15)))
    g *= amount * np.clip((db(a) - db(a.max()) + 54) / 20, 0.0, 1.0)
    delta = contour.curve(smooth(g, 2.0), len(x)) * (1.0 - guard)
    c *= delta[:, None]
    h = power(direct + c)
    adjust = np.clip(db(a) - db(h), -0.8, 0.8)
    gain = amp(contour.curve(smooth(adjust, 1.25), len(x)) * (1.0 - guard))
    return (direct + c) * gain[:, None] - direct


def reduce_lines(t, z):
    a = []
    for i in range(0, len(z) - 2 * SR, 4 * SR):
        f, p = signal.welch(z[i : i + 4 * SR].astype("f4"), SR, nperseg=8192, axis=0)
        a.append(db(p.mean(axis=1)))
    if not a:
        return z.copy()
    a = np.asarray(a)
    error = a - median_filter(a, (1, 43))
    active = a > np.max(a, axis=0) - 27
    weights = np.sum(active * (error > 0.7), axis=0) / (active.sum(0) + 1e-9)
    # Ease the highest persistent ridges. Leave low notes and short bright sounds alone.
    ampdb = np.median(error, axis=0)
    curve = -np.clip(ampdb - 0.32, 0, 4.65) * np.clip((weights - 0.48) * 2.8, 0, 1) * 0.74
    curve *= np.clip((f - 4600) / 4200.0, 0, 1) * np.clip((19300 - f) / 1800.0, 0, 1)
    curve = smooth(curve, 2.2)
    filt = signal.firwin2(3073, f, amp(curve), fs=SR, window=("kaiser", 7.5))
    filt[len(filt) // 2] -= 1.0
    out = signal.oaconvolve(z, filt[:, None], mode="same", axes=0)
    peaks = signal.find_peaks(-curve, distance=18)[0]
    peaks = peaks[np.argsort(curve[peaks])[:6]]
    t.meta["lines"] = {str(round(f[j])): round(float(curve[j]), 3) for j in peaks}
    return z + out * (1.0 - t.avoid)[:, None]


def regions(z):
    # Construct only the required windows. A sample-by-sample view of even
    # four seconds exceeds the signed 32-bit address space on WebAssembly.
    if z.ndim != 1 or len(z) < 4096:
        raise ValueError("Expected a complete mono analysis window")
    parts = np.lib.stride_tricks.as_strided(
        z,
        shape=(1 + (len(z) - 4096) // 2048, 4096),
        strides=(2048 * z.strides[0], z.strides[0]),
        writeable=False,
    )
    a = (parts - parts.mean(1, keepdims=True)) * signal.windows.hann(4096, sym=False)
    return fft.rfft(a, axis=1)


def fit(target, z, open_, bands, limit=0.75):
    h = regions(z)
    target = regions(target)
    # Derive the energy change including the sections protected by the transient envelope.
    mask = open_.copy()
    size = min(len(z) // 4, 4800)
    mask[:size] *= np.sin(np.linspace(0, np.pi / 2, size)) ** 2
    mask[-size:] *= np.cos(np.linspace(0, np.pi / 2, size)) ** 2
    adjustable = regions(z * mask)
    correction = z.copy()
    coeffs = []
    for j in bands:
        edge = dsp._ROOM_BANDS[j]
        sel = slice(*(int(np.ceil(hz * 4096 / SR)) for hz in edge))
        p = h[:, sel].ravel()
        q = adjustable[:, sel].ravel()
        r = target[:, sel].ravel()
        goal = np.vdot(r, r).real
        a = np.vdot(q, q).real
        b = np.vdot(p, q).real
        d = goal - np.vdot(p, p).real
        if b < 1.0e-6 or b < goal * 0.02:
            continue
        u = d / (b + np.sqrt(max(0, b * b + a * d)))
        gain = np.clip(u, amp(-limit) - 1, amp(limit) - 1)
        taps = 1025 if j <= 2 else 513
        fir = signal.firwin(taps, edge, window=("kaiser", 7.5), pass_zero=False, fs=SR)
        correction += gain * mask * signal.oaconvolve(z, fir, mode="same")
        coeffs.append(float(20 * np.log10(1.0 + gain)))
    return correction, coeffs


def sectional(x, y, allow, bands=(2, 3, 4, 5, 6), cap=0.68):
    allgain = []
    for a in range(0, len(y), 6 * SR):
        b = min(len(y), a + 6 * SR)
        if b - a < 4096:
            continue
        dist = []
        for sign in [1, -1]:

            def arr(v, a=a, b=b, sign=sign):
                return 0.5 * (v[a:b, 0] + sign * v[a:b, 1])

            channel, changes = fit(arr(x), arr(y), allow[a:b], bands, cap)
            dist.append(channel)
            allgain.extend(changes)
        y[a:b, 0] = dist[0] + dist[1]
        y[a:b, 1] = dist[0] - dist[1]
    return {
        "peak_db": float(max(np.abs(allgain), default=0)),
        "mean_db": float(np.mean(abs(np.asarray(allgain)))) if allgain else 0.0,
    }


def tune_early(t, y, amount=0.52):
    low = signal.sosfiltfilt(signal.butter(3, 1640, fs=SR, output="sos"), y, axis=0)
    for a, b, gap in zip(t.src, t.dst, np.diff(t.src, append=t.n)):
        if gap <= 7680 or b + 7680 >= len(y):
            continue
        p = np.sum(t.ref[a + 1200 : a + 3840] ** 2)
        if p < 0.07:
            continue
        z = y[b + 1920 : b + 3840]
        power = p - np.sum(y[b + 1200 : b + 1920] ** 2)
        move(z, low[b + 1920 : b + 3840], power, amount, 0.32, 336)
    t.meta["first_release"] = amount


def tune_release(t, y, amount=0.75):
    # Match the second half of longer tails to the original mix after color changes.
    low = signal.sosfiltfilt(signal.butter(3, 1960, fs=SR, output="sos"), y, axis=0)
    for a, b, gap in zip(t.src, t.dst, np.diff(t.src, append=t.n)):
        if gap <= 7680 or b + 7680 >= len(y):
            continue
        z = slice(b + 3840, b + 7680)
        p = np.sum(t.ref[a + 3840 : a + 7680] ** 2)
        if p < 0.2:
            continue
        move(y[z], low[z], p, amount, 0.23, 390)


def macrodynamics(t, y, amount=0.70):
    # Gentle RMS automation on the body between attacks. Account for each
    # 100 ms block's energy contribution to adjacent 400 ms measurements.
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    mid, err, valid = common.local_error(t.ref, y, t.s.pos)
    low = signal.sosfiltfilt(signal.butter(3, 1680, fs=SR, output="sos"), y, axis=0)
    low *= (1.0 - t.avoid)[:, None]
    n = len(mid) + 3

    def energy(z):
        return z[: n * 4800].reshape(n, -1).mean(axis=1)

    total = energy(y * y)
    cross = energy(low * y)
    p = np.convolve(total, np.ones(4), mode="valid")
    a = [np.where(valid, cross[i : i + len(mid)] / (p + 1e-15), 0.0) for i in range(4)]
    jac = sparse.diags(a, np.arange(4), shape=(len(mid), n), format="csr")
    delta = spsolve(
        jac @ jac.T + sparse.eye(len(mid), format="csr") * 0.08, np.where(valid, err, 0.0)
    )
    g = np.clip(jac.T @ delta * amount, -0.15, 0.15)
    g = smooth(g, 0.42)
    env = np.interp(np.arange(t.n), np.arange(n) * 4800 + 2400, g)
    y += low * (amp(env) - 1.0)[:, None]
    t.meta["local_match"] = {"max_gain_db": float(abs(g).max()), "amount": amount}


def spread(z, depth, stages=3):
    """Variable all-pass lattice. Both channels use the same coefficient.

    Vectorize across consecutive blocks. At depth <= .89 the largest absolute
    pole is .802. A 256-sample warm-up reduces missing state below 4e-25.
    Keep the filter state through each stage and compensate its DC delay.
    """
    if z.shape != (len(depth), 2) or not 2 <= stages <= 8:
        raise ValueError("Expected stereo and a matching depth envelope")
    step = 1024
    extra = -(len(z) + stages) % step
    audio = np.pad(z, ((0, stages + extra), (0, 0))).reshape(-1, step, 2)
    depth = np.pad(np.clip(depth, 0.0, 0.89), (0, stages + extra)).reshape(-1, step)
    for stage in range(stages):
        state = np.zeros((len(audio), 2))
        for t in range(-256, step):
            frames = audio[:, t] if t >= 0 else audio[:-1, t]
            level = depth[:, t] if t >= 0 else depth[:-1, t]
            memory = state if t >= 0 else state[1:]
            delay = 1.0 + ((stages - 1) if stage == 0 else -1.0) * level
            a = ((1.0 - delay) / (1.0 + delay))[:, None]
            b = np.sqrt(1.0 - a * a)
            next_memory = b * frames - a * memory
            if t >= 0:
                frames[:] = a * frames + b * memory
            memory[:] = next_memory
    return audio.reshape(-1, 2)[stages : stages + len(z)]


# Internal processing identifiers trace back to listening comparisons.
# 6 = drum tail, 7 = vocal overlap, 8 = bass overlap, 11 = attack
# transition, 12 = dense recovery, 17 = music, 18 = percussion.
class Detail:
    """All state is scoped to one render. Analysis proxies remain usable by Studio."""

    def __init__(self, session, mode):
        self.s = session
        self.mode = mode
        self.ref = session.x
        self.n = len(self.ref)
        events = dsp._stem_attacks(session.stem("drums"), SR)[0]
        self.src = events[(events > 4800) & (events < self.n - 4800)]
        self.dst = np.searchsorted(session.pos, self.src)
        self.meta = {}

    @cached_property
    def drums(self):
        return self.s.stem[self.s.stem.require("drums").name]

    @cached_property
    def voice(self):
        return self.s.stem[self.s.stem.require("lead").name]

    @cached_property
    def vowels(self):
        return metrics._lead_events(self.voice)

    def drums_pass(self, y):
        """Reference-match attack body in proportion to drum level. Spare the crest and consonants."""
        if not len(self.src):
            return
        d = levels(self.drums, self.src)
        soft, hard = np.percentile(d, [20, 85])
        amount = np.clip((hard - d) / max(1.0, hard - soft), 0.0, 1.0)
        low = signal.sosfiltfilt(
            signal.butter(3, 940, fs=SR, output="sos", btype="lowpass"), y, axis=0
        )
        n = SR // 40
        before = round(0.005 * SR)
        after = round(0.015 * SR)
        ramp = np.r_[
            np.sin(np.linspace(0.0, np.pi / 2, before)) ** 2,
            np.ones(n),
            np.cos(np.linspace(0.0, np.pi / 2, after)) ** 2,
        ]
        env = np.zeros(len(y))
        for i, j, w in zip(self.src, self.dst, amount):
            sl = slice(j - before, j + n + after)
            region = slice(before, before + n)
            orig = self.ref[i : i + n]
            z = y[sl]
            p = np.mean(orig**2)
            q = np.mean(z[region] ** 2)
            if min(p, q) < 1.0e-5:
                continue
            err = 10 * np.log10(p / q)
            if abs(err) < 0.025:
                continue
            peak = np.max(abs(z[before - 96 : before + 960]))
            if peak < 1e-5:
                continue
            crest = maximum_filter1d(abs(z).max(1), size=59)
            guard = np.clip((0.88 - crest / peak) / 0.20, 0.0, 1.0)
            factor = ramp * smooth(guard, 15.0)
            lever = np.mean((factor[region, None] * low[j : j + n]) * z[region]) / q
            if lever < 0.15:
                continue
            gain = np.clip((0.29 + 0.29 * w) * err / lever, -0.68, 0.68)
            out = env[sl]
            np.copyto(out, gain * factor, where=abs(gain * factor) > abs(out))
        y += low * (amp(env) - 1)[:, None]
        compensate(self, y, low)
        self.meta["drums"] = {
            "hits": len(self.src),
            "max_db": float(abs(env).max()),
            "soft_db": float(soft),
            "hard_db": float(hard),
        }

    def voice_pass(self, y):
        """Track high-band vocal articulation with extra protection for simultaneous drum hits."""
        a = contour.guide(self.ref, self.s.pos, True)
        b = contour.energy(y, True)
        v = contour.guide(self.voice, self.s.pos, True)
        strength = np.clip(smooth(v, 4) / (smooth(a, 4) + 1.0e-14) * 3, 0.0, 1.0)
        active = np.clip((db(smooth(v, 4)) - db(v.max()) + 42) / 20, 0.0, 1.0)
        near = np.searchsorted(self.src, self.vowels + 1200, side="right") > np.searchsorted(
            self.src, self.vowels - 1200
        )
        loc = np.searchsorted(self.s.pos, self.vowels)
        overlap = studio.guard(len(y), loc, np.where(near, 1.0, 0.45), 84, 52)
        o = overlap[120::240]
        gain = (0.28 + 0.58 * o) * np.maximum(strength * active, o)
        diff = db(smooth(a, 1.4)) - db(smooth(b, 1.4))
        move = smooth(np.clip(diff * gain, -0.48, 0.48), 0.85)
        dsp._room_eq(y, SR, (4000, 10000), 257, amp(contour.curve(move, len(y))) - 1, "stereo")
        self.meta["vocal"] = {
            "overlaps": int(near.sum()),
            "events": len(loc),
            "max_db": float(abs(move).max()),
        }

    def warmth(self, y):
        """Use the warmth tilt only when a passage has excess brightness vs its source."""
        energy = contour.energy(y)
        presence = contour.energy(y, True)
        ref = contour.guide(self.ref, self.s.pos)
        high = contour.guide(self.ref, self.s.pos, True)

        def ratio(a, b):
            return db(smooth(a, 43)) - db(smooth(b, 43))

        error = ratio(presence, energy) - ratio(high, ref)
        w = np.clip((error - 0.005) / 0.18, 0.0, 1.0)
        w *= np.clip((db(smooth(ref, 45)) - db(ref.max()) + 40) / 15, 0.0, 1.0)
        guard = studio.guard(len(y), self.dst, np.ones(len(self.dst)), 32, 38)
        np.maximum(
            guard,
            studio.guard(
                len(y), np.searchsorted(self.s.pos, self.vowels), np.ones(len(self.vowels)), 90, 54
            ),
            out=guard,
        )
        weight = contour.curve(smooth(w, 10), len(y)) * (1.0 - guard)
        for band, gain, taps in fidelity._WARM_BANDS:
            dsp._room_eq(y, SR, band, taps, amp(0.58 * gain * weight) - 1.0, "stereo")
        self.meta["warmth"] = {
            "max_fraction": float(weight.max() * 0.58),
            "mean_fraction": float(weight.mean() * 0.58),
        }

    @property
    def protect(self):
        return 1.0 - studio.guard(self.n, self.dst, np.ones(len(self.dst)), 25, 8)

    def afterbeats(self, band, y, kind):
        """Target 25–80 ms and 80–160 ms separately on a shared stereo envelope.
        Use a smooth approach to and exit from each window, cutting off at the next attack.
        """
        amp_env = np.zeros(len(y))
        x = self.ref
        if kind == 7:
            guide = self.voice
        elif kind == 8:
            guide = self.s.stem("bass")
        else:
            guide = None
        hits = 0
        for start, end in ((25, 80), (80, 160)):
            length = (end - start) * 48
            bound = np.diff(self.src, append=self.n) - start * 48
            full = np.minimum(length, bound - 240)
            loc = (
                (full >= 960)
                & (self.src + end * 48 < len(x) - 480)
                & (self.dst + end * 48 < len(x) - 480)
            )
            xx = self.src[loc] + start * 48
            yy = self.dst[loc] + start * 48
            for j, k, n in zip(xx, yy, full[loc]):
                a = x[j : j + n]
                z = y[k : k + n]
                b = band[k : k + n]
                ori = np.mean(a * a)
                cur = np.mean(z * z)
                if min(ori, cur) < 1.0e-5:
                    continue
                power = np.mean(b * b)
                cross = np.mean(b * z)
                if power < cur * 0.014 or cross < cur * 0.03:
                    continue
                if kind == 6:
                    mix = 0.68 if start == 25 else 0.55
                    cap = 0.58
                else:
                    stem = guide[j : j + n]
                    drum = self.drums[j : j + n]
                    share = np.mean(stem * stem) / (np.mean(drum * drum) + 0.10 * ori)
                    strength = np.clip((10 * np.log10(share + 1e-12) + 14) / 14.0, 0.0, 1.0)
                    if strength < 0.01:
                        continue
                    if kind == 8:
                        mix = (0.47 if start == 25 else 0.73) * strength
                        cap = 0.55
                    else:
                        mix = (0.70 if start == 25 else 0.56) * strength
                        cap = 0.62
                move = np.clip(mix * 10 * np.log10(ori / cur) * cur / cross, -cap, cap)
                # Leave a margin if the band has little power or reversed polarity.
                u = 10 ** (move / 20.0) - 1
                if abs(cur + 2 * u * cross + u * u * power - ori) >= abs(cur - ori):
                    continue
                ramp = min(480, n // 3)
                curve = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ramp))
                sl = amp_env[k : k + n]
                sl[:ramp] = move * curve
                sl[ramp:-ramp] = move
                sl[-ramp:] = move * curve[::-1]
                hits += 1
        amp_env *= self.protect
        y += band * (amp(amp_env) - 1.0)[:, None]
        self.meta["pass" + str(kind)] = {
            "windows": hits,
            "cap_db": float(abs(amp_env).max()),
            "mean_db": float(np.mean(abs(amp_env))),
        }

    def process(self, kind, y):
        if kind == 6:
            sos = signal.butter(3, 1850, fs=SR, output="sos", btype="lowpass")
        elif kind == 7:
            sos = signal.butter(4, [230, 3350], fs=SR, output="sos", btype="bandpass")
        elif kind == 8:
            sos = signal.butter(3, [32, 215], fs=SR, output="sos", btype="bandpass")
        band = signal.sosfiltfilt(sos, y, axis=0)
        self.afterbeats(band, y, kind)

    def track(self, part, y):
        sos = signal.butter(3, 2500 if part == 11 else 1820, fs=SR, output="sos", btype="lowpass")
        band = signal.sosfiltfilt(sos, y, axis=0)
        offsets = []
        for a, b, gap, render_gap in zip(
            self.src, self.dst, np.diff(self.src, append=self.n), np.diff(self.dst, append=self.n)
        ):
            # Keep at least the first 25 ms and the next hit untouched.
            if part == 12 and gap > 7680:
                continue
            end = min(gap - 240, render_gap - 216, 3840 if part == 11 else 7440)
            if end <= 1440:
                continue
            p = self.ref[a + 1200 : a + end]
            if np.mean(p * p) < 1.0e-5:
                continue
            z = y[b + 1200 : b + end]
            f = band[b + 1200 : b + end]
            if part == 11:
                n = min(720, len(p))
                before = z.copy()
                initial = np.sum(before * before)
                # Exchange energy between the transition and its following decay.
                # Tie the two changes together, backing off if there is little sustain.
                if n + 360 >= len(z):
                    continue
                for amount in (0.72, 0.45, 0.24, 0.11, 0.0):
                    z[:] = before
                    up = move(z[:n], f[:n], np.sum(p[:n] ** 2), amount, 0.8, 168)
                    power = initial - np.sum(z[:n] ** 2)
                    move(z[n:], f[n:], power, 1.0, 0.50, 280)
                    if abs(initial - np.sum(z * z)) < initial * 1.0e-5:
                        offsets.append(up)
                        break
            elif part == 12:
                # Use the available space to the next hit. Short gaps get a faster recovery.
                t = np.clip((gap / 48.0 - 45) / 115, 0.0, 1.0)
                amount = 0.86 - 0.19 * t
                offsets.append(move(z, f, np.sum(p * p), amount, 0.67, int(144 + t * 425)))
        if not offsets:
            return
        self.meta[f"move{part}"] = {
            "windows": len(offsets),
            "mean_db": float(np.mean(np.abs(offsets))),
            "cap_db": float(np.max(np.abs(offsets))),
        }

    def room_guard(self, y):
        # Over a hit, choose the closer of the two time-aligned room tails.
        # Smoothly return to the chosen room between drum events.
        p = self.ctrl
        err = []
        for a, b in zip(self.src, self.dst):

            def shape(z, j):
                seg = z[j : j + 1200]
                power = np.mean(seg**2)
                peak = np.max(abs(seg)) ** 2
                return np.array(
                    [db(power), db(peak) - db(power), db(np.max(abs(z[j - 96 : j + 960])) ** 2)]
                )

            ref = shape(self.ref, a)
            old = abs(ref - shape(p, b))
            new = abs(ref - shape(y, b))
            err.append(float(np.any(new > old + 0.0005)))
        guard = studio.guard(len(y), self.dst, np.array(err), 25, 11)
        y += (p - y) * guard[:, None]
        self.meta["room_guard_events"] = int(sum(err))
        # Short gaps provide less time for the room to clear.
        original = y.copy()
        self.track(12, y)
        y[:] = original + 0.34 * (y - original)
        self.meta["recovery_protection"] = 0.34

    @cached_property
    def rises(self):
        level = np.maximum.reduceat(abs(self.drums).max(axis=1), np.arange(0, self.n, 240))
        hist = signal.lfilter(np.ones(8) / 8, [1], np.r_[0.0, level[:-1]])
        rise = db(((level + 1e-6) / (hist + 1e-6)) ** 2)
        e = signal.find_peaks(rise, height=3, distance=10)[0]
        u = e[(e > 8) & (e < len(level) - 15) & (level[e] > 0.02 * level.max())] * 240
        return u, np.searchsorted(self.s.pos, u)

    @cached_property
    def avoid(self):
        # Use both short and slower attack detectors, and preserve consonant envelopes.
        loc = np.unique(np.r_[self.dst, self.rises[1]])
        guard = studio.guard(self.n, loc, np.ones(len(loc)), 26, 16)
        vo = np.searchsorted(self.s.pos, self.vowels)
        np.maximum(guard, studio.guard(self.n, vo, np.ones(len(vo)), 126, 21), out=guard)
        guard[:1600] = 1.0
        guard[-1600:] = 1.0
        return guard

    def use_color(self, z, part, strength):
        c = get_color(self, part)
        limits = (
            [670, 1650, 4100, 7100, 10900]
            if part == 17
            else [6700, 9960, 13900, 16100, 18200, 19400]
        )
        weights = [0.74, 1.0, 0.78, 0.56] if part == 17 else [0.46, 0.82, 1.0, 1.0, 0.37]
        y = z.copy()
        for lo, hi, w in zip(limits, limits[1:], weights):
            ret = blend(z, c, self.avoid, (lo, hi), strength * w)
            y += ret
            del ret
        self.meta["color" + str(part)] = {
            "source": sources[part],
            "edges": limits,
            "amount": strength,
            "mix": weights,
        }
        return y

    def polish(self, y):
        self.meta["image_match"] = sectional(self.ctrl, y, 1.0 - self.avoid)
        self.meta["treble_match"] = sectional(self.ref, y, 1.0 - self.avoid, (4, 5), 0.87)
        restore_syllables(self, y, 0.75)
        tune_release(self, y, 0.51)
        macrodynamics(self, y, 0.68)

    def partials(self, x):
        # High harmonics tied to the local brightness of the mix. Retain the
        # stereo relationship by normalizing both channels with the same envelope.
        guide = harmonics._bandpass(x, (4350, 11500))
        p = np.sqrt(smooth(contour.energy(guide), 4.6))
        peak = np.quantile(p, 0.90)
        # Silence and sparse passages must never produce a zero normalization factor.
        if not np.any(p):
            return np.zeros_like(x)
        level = np.maximum(max(0.28 * peak, 1.0e-12), p)
        env = contour.curve(level, len(x))
        guide /= env[:, None]
        output = np.empty_like(x)
        for start in range(0, len(x), SR * 2):
            stop = min(len(x), start + SR * 2)
            a, b = max(0, start - 900), min(len(x), stop + 900)
            z = signal.resample_poly(guide[a:b], 8, 1, axis=0)
            # A continuous, gently asymmetric saturator. Reject the fundamental.
            u = (np.sqrt(z * z + 0.36) - 0.6) * 0.76 + 0.32 * (np.tanh(0.94 * z) - 0.94 * z)
            output[start:stop] = signal.resample_poly(u, 1, 8, axis=0)[start - a : stop - a]
        output *= env[:, None]
        return harmonics._bandpass(output, (9700, 22200))

    def restore(self, y, strength):
        z = self.partials(y)
        # Follow local energy, rolling off gradually towards the Nyquist limit.
        # Preserve the same RMS in the source's two broad upper bands.
        limits = [9900, 12750, 16000, 18500, 22000]
        blend_pct = [0.13, 0.32, 0.58, 0.65]
        vocal = self.mode == "vocal-air"
        extra = 1.0
        if vocal:
            voice = smooth(contour.guide(self.s.stem("lead"), self.s.pos), 16.0)
            music = smooth(contour.energy(y), 16.0)
            v = np.clip(voice / (music + 1.0e-9) * 3.0, 0.0, 1.0)
            extra = contour.curve(1.0 - 0.52 * smooth(v, 6.0), self.n)
            self.meta["vocal_reduction"] = 0.52
        delta = np.zeros_like(y)
        for a, b, w in zip(limits, limits[1:], blend_pct):
            a0 = fidelity._band(y, (a, b), 769)
            candidate = fidelity._band(z, (a, b), 769)
            p = envelope(a0, 4.0)
            q = envelope(candidate, 4.0)
            ratio = np.minimum(
                np.sqrt((p + 1e-18) / (q + 1e-16)), np.sqrt(p.mean() / max(q.mean(), 1e-24)) * 3.0
            )
            gain = contour.curve(smooth(ratio, 2.0), self.n)
            enable = np.clip((db(p) - db(p.max()) + 44) / 19.0, 0.0, 1.0)
            wgt = (
                (1.0 - self.avoid)
                * contour.curve(smooth(enable, 2.0), self.n)
                * w
                * strength
                * extra
            )
            for start in range(0, self.n, SR):
                sl = slice(start, start+SR)
                scale = wgt[sl]
                delta[sl] += (
                    a0[sl] * (np.sqrt(1.0 - scale * scale) - 1.0)[:, None]
                    + candidate[sl] * (gain[sl] * scale)[:, None]
                )
            del a0, candidate, gain, wgt
        self.meta["treble"] = {
            "input": [4350, 11500],
            "limits": limits,
            "shares": blend_pct,
            "amount": strength,
        }
        y += delta

    def protected_mix(self, direct, room):
        """Match the room, drum body, stereo image and decay to the recording."""
        s = self.s
        s.room = room
        base, pos = s._print(38, dry=direct)
        s.__dict__.pop("room", None)
        tuned = fidelity.matched(s.x, base, s.stem, pos, s.target)
        del base
        y = fidelity.anchored(s.x, tuned, s.stem, pos, s.target)
        del tuned
        y = fidelity.presence(57, s.x, y, s.stem, pos, s.target)
        y = fidelity.drum_body(s.x, s._fade(73, y), s.stem, pos, s.target)
        self.warmth(y)
        self.drums_pass(y)
        self.voice_pass(y)
        restore_image(self, y)
        restore_syllables(self, y, 0.78)
        common.match(y, s.target)
        if len(s.stem.roles.get("bass", [])) == 1:
            self.process(8, y)
        self.process(7, y)
        self.process(6, y)
        self.drums_pass(y)
        restore_image(self, y)
        contour._adjust_levels(self.ref, y, s.pos, 0.37, 0.11, 0.72)
        fidelity._short_peaks(self.ref, y, self.drums, s.pos)
        contour.transient(self.ref, y, s.pos, self.drums)
        restore_syllables(self, y, 0.54)
        common.match(y, s.target)
        return y

    def prepare(self, tick):
        s = self.s
        dry = s.dry
        tick(54, "Matching the dry sound across vocal sections")
        aligned = contour.warp(s.x, s.pos)
        common.match(aligned, s.target)
        direct = section_blend(s, dry, aligned)
        del aligned, dry
        s.__dict__.pop("dry", None)
        tick(57, "Balancing instrument and vocal rooms")
        original = s.room
        wet = grouped(s)
        wet *= common.rms(original) / max(1.0e-12, common.rms(wet))
        wet = 0.80 * original + 0.20 * wet
        if self.mode != "natural-highs":
            original = None
        tick(61, "Protecting drum attacks and vocal consonants")
        self.ctrl = rounded(self.protected_mix(direct, wet))
        del wet
        if self.mode == "natural-highs":
            # A second room pass reads the stems again, so release the first pair.
            for field in ("drums", "voice"):
                self.__dict__.pop(field, None)
            tick(69, "Comparing room decays between hits")
            y = self.protected_mix(direct, original)
            self.room_guard(y)
        else:
            y = self.ctrl.copy()
        del direct, original, self.ctrl
        for part in (11, 12):
            self.track(part, y)
        restore_syllables(self, y, 0.36)
        common.match(y, s.target)
        return rounded(y)

    def color(self, base, tick):
        self.ctrl = base
        tick(77, "Restoring harmonics from the instrument stems")
        y = self.use_color(base, 17, 0.118)
        if self.mode == "natural-highs":
            z = reduce_lines(self, base)
            z += 0.93 * (y - base)
            del y
            tick(80, "Restoring percussion detail")
            z += 0.84 * (self.use_color(base, 18, 0.245) - base)
            y = spread(z, 0.89 * (1.0 - self.avoid), 3)
            del z
        self.polish(y)
        if self.mode == "natural-highs":
            tune_early(self, y)
        del self.ctrl
        return rounded(y)

    def finish(self, base, tick):
        tick(84, "Matching upper harmonics in four bands")
        y = base.copy()
        self.restore(y, 0.96 if self.mode == "vocal-air" else 1.0)
        tick(88, "Checking stereo balance and vocal recovery")
        allowed = 1.0 - self.avoid
        self.meta["eq1"] = sectional(base, y, allowed, (4, 5, 6, 7), 1.5)
        self.meta["eq2"] = sectional(self.ref, y, allowed, (4, 5), 0.83)
        restore_syllables(self, y, 0.78)
        tune_early(self, y, 0.44)
        tune_release(self, y, 0.36)
        macrodynamics(self, y, 0.42)
        if self.mode == "vocal-air":
            self.meta["eq3"] = sectional(self.ref, y, allowed, (4, 5), 0.91)
        return y


def rounded(y):
    if not np.isfinite(y).all():
        raise ValueError("Non-finite audio in high-frequency detail")
    if np.max(abs(y)) >= 1.0:
        raise common.HeadroomError("Insufficient intermediate headroom for high-frequency detail.")
    out = common.printed(y, 2914)
    out[[0, -1]] = 0.0
    return out


def balance(x):
    """Overall mono and side energy relative to stereo power, in dB."""
    total = np.zeros(2)
    for start in range(0, len(x), SR):
        a, b = x[start : start + SR].T
        total += [np.sum((a + b) ** 2), np.sum((a - b) ** 2)]
    return db(total / (total.sum() + 1.0e-20) + 1.0e-7)


def safe_mix(base, candidate, target, report):
    """Back off both detail stages together, never attenuate only one channel."""
    reference = balance(base)
    for amount in (1.0, 0.75, 0.5, 0.25, 0.0):
        y = (
            candidate
            if amount == 1
            else base
            if amount == 0
            else base + amount * (candidate - base)
        )
        if not np.isfinite(y).all():
            raise ValueError("Non-finite audio in high-frequency detail")
        if np.max(abs(y)) >= 1.0:
            if not amount:
                raise common.HeadroomError("Insufficient headroom in the detail base")
            continue
        z = rounded(y) if amount else base
        shift = balance(z) - reference
        if abs(shift[0]) > 0.10 or abs(shift[1]) > 0.25:
            continue
        meter = common.meter(z)
        if abs(meter["lufs"] - target) > 0.05:
            continue
        if meter.get("dbtp", -100) > -1.0 or dsp._true_peak_db(z, 8) > -1.0:
            if not amount:
                raise common.HeadroomError("High-frequency detail exceeds the peak limit")
            continue
        report.update(
            strength=amount, mono_change_db=float(shift[0]), side_change_db=float(shift[1])
        )
        if amount < 1:
            report["warning"] = "Reduced harmonic detail to protect levels and stereo balance."
        return z
    raise ValueError("High-frequency detail failed the level or stereo checks. Try Off.")


def process(session, report, tick=lambda progress, message: None):
    """Run an opt-in finish in a private session so other renders stay unchanged."""
    from copy import copy

    t = Detail(copy(session), report["mode"])
    if not len(t.src):
        raise ValueError("No usable drum attacks. Select Off for this mix.")
    base = t.prepare(tick)
    # Cache the attack mask while the decoded stems are still resident.
    _ = t.avoid
    for field in ("drums", "voice"):
        t.__dict__.pop(field, None)
    color = t.color(base, tick)
    candidate = t.finish(color, tick)
    report["processing"] = t.meta
    return safe_mix(base, candidate, session.target, report)
