"""Rap Focus. Stereo-linked source matching with separate voice, drum and instrument spaces."""
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d as smooth

from . import common, contour, dsp, fidelity, rap_partition, studio
from .common import SR, amp, db, rms

ROOM_RATIO = .148
# Send gain, width, lo/hi cutoffs (Hz), delay (ms), decay (s), deterministic room seed.
_ROOMS = {
    "lead": (.16, .58, 240, 8200, 27, .54, 917),
    "drums": (.19, .73, 250, 10300, 10, .236, 600),
    "backing": (.29, 1., 305, 9500, 38, .74, 983),
    "instrument": (.25, .98, 190, 11900, 19, .64, 913),
}
# Match overlapping bands on the unwarped timeline. Each stage measures the
# residual left by the previous stage, with quicker response for consonants.
_BANDS = (
    ((60, 320), 18., 1.25, 3),
    ((320, 1400), 10., 1.55, 3),
    ((1400, 4050), 6., 1.75, 4),
    ((4050, 9800), 2.6, 5., 4),
    ((9800, 15600), 4., 4., 4),
    ((15500, 22000), 6., 4.8, 5),
)


def settings():
    return dict(wet_ratio=ROOM_RATIO, room_rms_ratio=ROOM_RATIO, reamp_buses=4,
                transient_protection=True, section_tonal_matching=True,
                source_aware_treble=True, edge_fade_ms=[12, 24])


def _fit(signal_in, reference, amount=1.):
    return signal_in * (amount * rms(reference) / max(1.e-10, rms(signal_in)))


def _filter(z, edges, order=3, mode="bandpass"):
    sos = signal.butter(order, edges, btype=mode, fs=SR, output="sos")
    return signal.sosfiltfilt(sos, z, axis=0)


def _color(x, stems, tick, comb):
    y = rap_partition.reamp(x, stems, tick)
    tick(58, "Restoring harmonic detail")
    kernel = comb(x) if comb else dsp.build_linear_phase_comb_fir(x, SR, max_cut_db=3.)
    y = dsp.apply_linear_phase_fir(y, kernel)
    y = dsp.hiphop_analog_hf_regenerate(y, SR, xover_hz=10800., air_mix=1.13, os_factor=8)
    y = dsp.analog_allpass_cascade(y, SR, (3200., 5500., 8400., 11900., 15500.),
                                   (3550., 6050., 9150., 12700., 16400.), q=.72)
    y = dsp.elliptical_sub_mono_and_ms_bloom(y, SR, sub_hz=95., side_lift_db=.75, bloom_hp_hz=320.)
    y = dsp.oversampled_class_a_sat(y, SR, drive=1.26, asym=.020, wet=.14,
                                   hp_protect_hz=115., ms_mode=True, os_factor=8)
    return _fit(y, x)


def _room(x, stems):
    """Retain the natural decay in the pauses. Keep the bass out of the room send."""
    wet = np.zeros_like(x)
    for name in stems:
        role = dsp.individual_stem_role(name)
        if role == "bass":
            continue
        z = stems[name]
        if rms(z) < 1.e-6:
            del z
            continue
        level, width, lo, hi, pre, decay, seed = _ROOMS.get(role, _ROOMS["instrument"])
        ir = dsp.make_diffused_stereo_ir(SR, decay, pre, lo, hi, seed)
        tail = dsp.apply_stereo_ir(z, ir, 1.) - z
        tail = _filter(tail, (lo, hi))
        tail = tail.mean(axis=1)[:, None] * (1. - width) + width * tail
        wet += _fit(tail, z, level)
        del z, tail
    wet = dsp.apply_edge_fade(wet, SR, ms=23)
    e = db(smooth(contour.energy(wet), 21))
    g = amp(np.clip(.22 * (np.percentile(e, 66) - e), -6, 7))
    wet *= contour.curve(smooth(g, 8), len(wet))[:, None]
    wet = _fit(wet, x, ROOM_RATIO)
    edge = min(len(x) // 5, SR // 2)
    wet[:edge] *= np.sin(np.linspace(0, np.pi / 2, edge))[:, None] ** 2
    wet[-edge:] *= np.sin(np.linspace(np.pi / 2, 0, edge))[:, None] ** 2
    return wet


def _match_bands(x, y):
    for band, sigma, limit, order in _BANDS:
        a = smooth(contour.energy(_filter(x, band, order)), sigma)
        z = _filter(y, band, order)
        b = smooth(contour.energy(z), sigma)
        active = np.clip((db(b) - max(db(b.max()) - 62, -110.)) / 16, 0, 1)
        gain = np.clip(.96 * (db(a) - db(b)), -limit, min(3., limit)) * active
        # Interpolate linear gain, preserving the measured response between frame centers.
        y += z * contour.curve(amp(smooth(gain, sigma * .28)) - 1., len(y))[:, None]
        del z


def _protect(x, y, drums):
    events, weights = dsp._stem_attacks(drums, SR)
    hits = studio.guard(len(x), events, np.clip(1.4 * weights, .42, 1.), 22, 28)
    delta = y - x
    delta -= .90 * _filter(delta, 119, mode="lowpass")
    return x + delta * (1. - .89 * hits[:, None])


def _attacks(x, y, stems, pos, target):
    drums = stems("drums")
    lead = stems("lead")
    for _ in range(2):
        fidelity._restore_attacks(x, y, pos, drums, lead)
        fidelity._short_peaks(x, y, drums, pos)
        contour.transient(x, y, pos, drums)
    del lead, drums
    return fidelity.drum_body(x, y, stems, pos, target)


def process(x, stems, pos, target, *, tick=lambda *_: None, comb=None):
    """Render once at original duration, without a final compressor or limiter."""
    y = _color(x, stems, tick, comb)
    tick(65, "Balancing the vocal and drum rooms")
    y += _room(x, stems)
    tick(71, "Matching the original tone")
    _match_bands(x, y)
    y = _protect(x, y, stems("drums"))
    tick(76, "Preserving the rhythm and bass")
    y = contour.warp(y, pos)
    y = fidelity.matched(x, y, stems, pos, target)
    tick(82, "Matching vocal and low-end dynamics")
    y = fidelity.anchored(x, y, stems, pos, target)
    tick(86, "Restoring the attack of each drum hit")
    y = _attacks(x, y, stems, pos, target)
    y = fidelity.fade_edges(y)
    common.match(y, target)
    y = common.printed(y, 3109)
    y[[0, -1]] = 0.
    return y
