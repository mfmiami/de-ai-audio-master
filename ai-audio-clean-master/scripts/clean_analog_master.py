#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26.0",
#   "scipy>=1.11.0",
#   "soundfile>=0.12.1",
# ]
# ///
"""
DeAI Audio (v2.17.0): Standalone Time-Domain Cleanup & Linear-Phase Mastering CLI.

Classic processing runs locally with numpy, scipy and soundfile.
The optional stereo splitter requires Node.js 22+ and caches verified model downloads.
Stem presets and MP3 export require FFmpeg.
Supports five Hi-Fi 8x-oversampled (384 kHz internal) acoustic/stem-dominance archetypes
with automatic stem-based AND stereo-only auto-routing, per-stem energy-adaptive drive scaling,
elliptical sub-bass mono tightening, M/S stereo bloom, an optional --no-limiter wide-dynamic
bypass (skips mix-bus compression and the 8x soft-knee true-peak ceiling), and optional
metadata-free 320 kbps MP3 export:

- electronic (synth-led: EDM, House, Techno, Synthpop, Trance, Ambient):
  1. 87.5%-overlap exact additive 2-way Wiener stem split (vocal-guarded 1.4x, sub-90 Hz protected)
  2. Target-stem 8x Class-A saturation (>120 Hz) + 12-tap Lanczos-6 BBD stereo chorus + warm BPM delay
  3. Zero-STFT-framing full-mix chain: 4097-tap linear-phase comb FIR (<=2.4 dB), 8x-oversampled
     analog air regeneration above 15.2 kHz (preserving open 4-15 kHz sparkle), analog allpass
     cascade, slow tonal breath, stereo-linked Lanczos-8 micro-tempo breath, elliptical <95 Hz
     sub-mono + M/S width bloom (+0.75 dB Side >350 Hz), 8x M/S Class-A sheen, 2049-tap linear-phase
     mastering contour (+0.45 dB @ 55 Hz, -0.55 dB @ 240 Hz, +0.30 dB @ 9.5 kHz), 1.2% console
     crosstalk, and 24-bit 1-LSB TPDF clean 44-byte WAV export.

- vocal-dance with compatible stems, FFmpeg and the packaged comparison modules:
  Use 84 by default, or 73 without the drum-body adjustment. Both preserve the full
  length with 0% global varispeed and a 16% room return. Use --fidelity classic
  for the original settings described below.

- classic vocal-dance (vocal-led electronic: Progressive House, Vocal EDM, Dance-Pop, Electropop, Melodic Bass):
  1. 87.5%-overlap exact additive 4-way Wiener partition (Vocals + Drums + Bass + Synth/Melodic)
  2. Energy-adaptive per-stem 8x studio chains (peak-only de-ess + 8x triode warmth + clean 2.2%
     short studio plate on vocals, dry sub-105 Hz protected 18% parallel 8x tape drums with zero
     room haze, sub-115 Hz protected 8x bass warmth, and 8x Class-A + >950 Hz Lanczos-6 BBD
     stereo sheen + clean 2.8% BPM stereo delay on synths/keys)
  3. Full-mix Balanced-HiFi vocal-dance chain: 4097-tap comb FIR (<=2.8 dB), 8x analog HF
     regeneration above 11.2 kHz (82% replace, open to 22.6 kHz), hybrid 5-stage allpass
     (stereo-linked 2.6/4.1 kHz mid + gentle high-band L/R 5.4-14.5 kHz preserving exact mono
     focus), 2.2% tight studio early-reflection glue, true dual-mono 3-band bus glue
     (<=0.95 dB GR, bypassed when --no-limiter is set), smooth +/-0.40 dB dual-mono analog
     console EQ tolerances, wobble-free constant +1.25% tape varispeed (zero LFO vocal warble),
     elliptical <90 Hz sub-mono + subtle air width, dual-mono 8x Class-A output transformers,
     2049-tap linear-phase tonal lock (35 Hz - 16 kHz matched to original), 1.2% console
     crosstalk, and 24-bit TPDF export.

- rock (guitar/band-led: Rock, Metal, Indie, Punk, Country, Acoustic Guitar Band):
  1. 87.5%-overlap exact additive 4-way Wiener partition (Vocals + Drums + Guitar + Bass/Rest)
  2. Energy-adaptive per-stem 8x-oversampled studio rock chains (Vocals, Drums, 4x12 Guitar, Bass)
  3. Full-mix rock chain: 4097-tap comb FIR (<=3.0 dB), 15-ips tape rolloff (10.5 kHz) + 8x analog
     HF regeneration, 5-stage allpass, 4.2% live-room glue, 1.8:1 3-band bus glue, -1.1 dB @ 180 Hz,
     +1.15% tape varispeed + human drummer pocket via Lanczos-8, elliptical <105 Hz sub-mono +
     M/S bloom, 8x M/S Class-A sheen, 2% console crosstalk, and 24-bit TPDF export.

- hiphop (vocal/drum/bass-led: Hip-Hop, Trap, R&B, Vocal Pop, Soul, Afrobeats, Reggaeton):
  1. 87.5%-overlap exact additive 4-way Wiener partition (Vocals + Drums + Bass + Sample/Melodic)
  2. Energy-adaptive per-stem 8x studio hip-hop chains (dry vocal preamp/de-ess, sub-95 protected
     parallel tape drum bus, 808-safe bass harmonics, Class-A + Lanczos-6 BBD sample warmth)
  3. Full-mix hip-hop chain: 4097-tap comb FIR (<=3.0 dB), 8x HF regeneration above 10.8 kHz
     (open to 21.5 kHz), 5-stage allpass, 2.4% tight room glue, sub-friendly 3-band bus glue,
     +1.10% MPC/tape varispeed + tight groove pocket, elliptical <95 Hz sub-mono + M/S bloom,
     8x M/S Class-A sheen, 1.8% console crosstalk, 8x soft-knee peak ceiling, and 24-bit TPDF export.

- acoustic (unplugged/orchestral: Solo Piano, Jazz, Classical, Strings, Acoustic Vocal Ballads):
  1. 87.5%-overlap exact additive 4-way Wiener partition (Vocals + Keys/Strings + Acoustic/Other + Bass/Perc)
  2. Energy-adaptive ribbon/condenser 8x studio chains (no harsh drum crush or guitar cab)
  3. Full-mix acoustic chain: 4097-tap comb FIR (<=2.6 dB), 8x HF regeneration above 11.8 kHz,
     4-stage allpass, 3.8% wooden hall ambience, ultra-gentle 1.4:1 dynamic preservation, pitch-true
     0.0% default varispeed + natural rubato micro-timing, gentle <80 Hz sub tightening + M/S bloom,
     8x M/S Class-A sheen, 1.6% console crosstalk, and 24-bit TPDF export.
"""

import argparse
import sys
from contextlib import nullcontext
from importlib import import_module
import glob
import json
import math
import os
import re
import shutil
import subprocess
import time
import numpy as np
import soundfile as sf
from scipy import signal


_HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _bs1770_k_weight(x_stereo, sr):
    """ITU-R BS.1770-4 Stage 1 (pre-filter shelf) + Stage 2 (RLB high-pass) at arbitrary sample rate."""
    if sr == 48000:
        b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
        a1 = np.array([1.0, -1.69065929318241, 0.73248077421585])
        b2 = np.array([1.0, -2.0, 1.0])
        a2 = np.array([1.0, -1.99004745483398, 0.99007225036621])
    else:
        f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
        K = math.tan(math.pi * f0 / sr)
        Vh = 10.0 ** (G / 20.0)
        Vb = Vh ** 0.4996667741545416
        a0 = 1.0 + K / Q + K * K
        b1 = np.array([(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0])
        a1 = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])
        f_hp, Q_hp = 38.13547087602444, 0.5003270373238773
        K2 = math.tan(math.pi * f_hp / sr)
        a0_2 = 1.0 + K2 / Q_hp + K2 * K2
        b2 = np.array([1.0, -2.0, 1.0]) / a0_2
        a2 = np.array([1.0, 2.0 * (K2 * K2 - 1.0) / a0_2, (1.0 - K2 / Q_hp + K2 * K2) / a0_2])
    y = signal.lfilter(b1, a1, x_stereo, axis=0)
    y = signal.lfilter(b2, a2, y, axis=0)
    return y


def measure_lufs_lra_tp_python(x_stereo, sr):
    """Pure-Python ITU-R BS.1770-4 integrated LUFS, EBU R128 LRA, and 4x oversampled True Peak."""
    y = _bs1770_k_weight(x_stereo, sr)
    lufs = _integrated_lufs(y, sr)
    n = len(y)
    hop = int(round(0.1 * sr))
    lra = 0.0
    st_len = int(round(3.0 * sr))
    if n >= st_len:
        cs0 = np.concatenate([[0.0], np.cumsum(y[:, 0] ** 2)])
        cs1 = np.concatenate([[0.0], np.cumsum(y[:, 1] ** 2)])
        n_st = 1 + (n - st_len) // hop
        s_idx = np.arange(n_st) * hop
        z_st = ((cs0[s_idx + st_len] - cs0[s_idx]) + (cs1[s_idx + st_len] - cs1[s_idx])) / st_len
        l_st = -0.691 + 10.0 * np.log10(np.maximum(z_st, 1e-15))
        m_abs = l_st > -70.0
        if np.any(m_abs):
            g_st = -0.691 + 10.0 * math.log10(max(float(np.mean(z_st[m_abs])), 1e-15)) - 20.0
            valid = l_st[l_st > g_st]
            lra = float(np.percentile(valid, 95) - np.percentile(valid, 10)) if len(valid) >= 2 else 0.0

    return round(lufs, 1), round(lra, 1), round(_true_peak_db(x_stereo), 1)


def _integrated_lufs(y, sr):
    """Unrounded integrated loudness of K-weighted stereo samples."""
    blk_len = int(round(0.4 * sr))
    hop = int(round(0.1 * sr))
    n = len(y)
    if n < blk_len:
        ms = float(np.mean(y[:, 0] ** 2) + np.mean(y[:, 1] ** 2))
        lufs = -0.691 + 10.0 * math.log10(max(ms, 1e-15))
    else:
        n_blocks = 1 + (n - blk_len) // hop
        cs0 = np.concatenate([[0.0], np.cumsum(y[:, 0] ** 2)])
        cs1 = np.concatenate([[0.0], np.cumsum(y[:, 1] ** 2)])
        idx = np.arange(n_blocks) * hop
        z = ((cs0[idx + blk_len] - cs0[idx]) + (cs1[idx + blk_len] - cs1[idx])) / blk_len
        l_blk = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-15))
        above_abs = l_blk > -70.0
        if not np.any(above_abs):
            lufs = -70.0
        else:
            g_rel = -0.691 + 10.0 * math.log10(max(float(np.mean(z[above_abs])), 1e-15)) - 10.0
            above_rel = l_blk > g_rel
            lufs = -0.691 + 10.0 * math.log10(max(float(np.mean(z[above_rel])), 1e-15)) if np.any(above_rel) else -70.0

    return lufs


def _true_peak_db(audio, factor=4):
    """Unrounded peak with filter context on both sides of every internal block."""
    peak = 1e-9
    # resample_poly's default FIR spans 10 input samples on either side.
    block, pad = 524288, 32
    for start in range(0, len(audio), block):
        end = min(start + block, len(audio))
        left, right = max(0, start - pad), min(len(audio), end + pad)
        for channel in audio[left:right].T:
            up = signal.resample_poly(channel, factor, 1)
            valid = up[(start - left) * factor:(end - left) * factor]
            peak = max(peak, float(np.max(np.abs(valid))))
    return 20.0 * math.log10(peak)


def measure_lufs_lra_tp(path, force_python=False):
    """Measure LUFS, LRA, and True Peak via ffmpeg ebur128 if available, else pure-Python BS.1770-4."""
    if _HAS_FFMPEG and not force_python:
        cmd = ["ffmpeg", "-nostats", "-i", path, "-filter_complex", "ebur128=peak=true", "-f", "null", "-"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        out = proc.stderr
        m_i = re.findall(r"I:\s+(-?\d+\.\d+)\s+LUFS", out)
        m_lra = re.findall(r"LRA:\s+(-?\d+\.\d+)\s+LU", out)
        m_p = re.findall(r"Peak:\s+(-?\d+\.\d+)\s+dBFS", out)
        if m_i and m_p:
            lra = float(m_lra[-1]) if m_lra else 0.0
            return float(m_i[-1]), lra, float(m_p[-1])
    x, sr = sf.read(path, dtype="float64")
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    return measure_lufs_lra_tp_python(x, sr)


def write_wav_24bit_tpdf(path, x_float64, sr, seed=9999):
    """Write clean 44-byte 24-bit PCM stereo WAV with 1-LSB triangular-PDF (TPDF) dither."""
    rng = np.random.default_rng(seed)
    lsb = 1.0 / float(1 << 23)
    dither = (rng.uniform(-1.0, 1.0, size=x_float64.shape) + rng.uniform(-1.0, 1.0, size=x_float64.shape)) * (0.5 * lsb)
    y = np.clip(x_float64 + dither, -1.0 + lsb, 1.0 - lsb)
    sf.write(path, y, sr, subtype="PCM_24")


def write_clean_mp3(wav_path, mp3_path, bitrate="320k", *, overwrite=True):
    """Encode a metadata-free MP3 from a rendered WAV using ffmpeg (if installed)."""
    if not _HAS_FFMPEG:
        print("Warning: ffmpeg not found; skipping --mp3 export.")
        return None
    cmd = [
        "ffmpeg", "-y" if overwrite else "-n", "-v", "error", "-i", wav_path,
        "-map_metadata", "-1", "-id3v2_version", "0",
        "-c:a", "libmp3lame", "-b:a", bitrate, mp3_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"Warning: ffmpeg MP3 encode failed: {proc.stderr.strip()}")
        return None
    return mp3_path


def _dyadic_fft_bpm(seg, sr, rate=200.0, bpm_lo=85.0, bpm_hi=170.0):
    """Dyadic FFT tempogram (scores 0.5x + 1x + 2x + 4x beat harmonics to resist subharmonic traps)."""
    hop = max(1, int(round(sr / rate)))
    n = len(seg) // hop
    if n < 64:
        return 120.0
    env = np.sqrt(np.mean(seg[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    odf = np.maximum(0.0, np.diff(env))
    odf = odf - np.mean(odf)
    nfft = 1 << int(np.ceil(np.log2(max(len(odf) * 4, 256))))
    spec = np.abs(np.fft.rfft(odf * np.hanning(len(odf)), n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / rate)
    bpms = freqs * 60.0
    idx = np.where((bpms >= bpm_lo) & (bpms <= bpm_hi))[0]
    if len(idx) == 0:
        return 120.0
    s = (spec[idx]
         + 0.6 * spec[np.maximum(idx // 2, 1)]
         + 0.6 * spec[np.minimum(idx * 2, len(spec) - 1)]
         + 0.35 * spec[np.minimum(idx * 4, len(spec) - 1)])
    best = idx[int(np.argmax(s))]
    return round(float(bpms[best]), 1)


def estimate_bpm(x_stereo, sr, drums_stereo=None):
    """Estimate BPM using a dyadic FFT tempogram (kick-band on Drums stem when available)."""
    if drums_stereo is not None and np.std(drums_stereo) > 1e-5:
        M = 0.5 * (drums_stereo[:, 0] + drums_stereo[:, 1])
        M = signal.sosfiltfilt(signal.butter(4, [40.0, 140.0], btype="bandpass", fs=sr, output="sos"), M)
        return _dyadic_fft_bpm(M, sr, rate=200.0)
    M = 0.5 * (x_stereo[:, 0] + x_stereo[:, 1])
    return _dyadic_fft_bpm(M, sr, rate=200.0)


def detect_profile_from_stereo(orig, sr=48000):
    """
    Stereo-only (stemless) acoustic archetype classifier using spectral balance,
    Mid/Side width, and transient envelope contrast:
      - 'acoustic':   minimal sub-bass (<120 Hz), midrange organic instruments/vocals
      - 'hiphop':     strong percussive sub/kick contrast + dry centered vocal/beat
      - 'rock':       live-band mid-high dynamics + tighter stereo mid field than EDM synths
      - 'electronic': wide stereo synth wall & sustained sub/pad density
    """
    M = 0.5 * (orig[:, 0] + orig[:, 1])
    S = 0.5 * (orig[:, 0] - orig[:, 1])
    fq, P = signal.welch(M, sr, nperseg=min(8192, max(1024, len(M) // 2)))
    _, Ps = signal.welch(S, sr, nperseg=min(8192, max(1024, len(S) // 2)))

    def band_e(lo, hi, arr=P):
        m = (fq >= lo) & (fq < hi)
        return float(np.sum(arr[m])) + 1e-20 if np.any(m) else 1e-20

    tot = band_e(20.0, min(20000.0, sr * 0.45))
    sub_r = 10.0 * math.log10(band_e(30.0, 120.0) / tot)
    mid_r = 10.0 * math.log10(band_e(300.0, 3000.0) / tot)
    side_mid = 10.0 * math.log10(band_e(300.0, 6000.0, Ps) / band_e(300.0, 6000.0, P))

    hop = max(1, int(round(sr * 0.01)))
    n = len(M) // hop
    if n < 20:
        return "electronic"

    env = np.sqrt(np.mean(M[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    env_crest = 20.0 * math.log10(float(np.percentile(env, 98)) / (float(np.median(env)) + 1e-12))

    sub_sig = signal.sosfilt(signal.butter(4, [40.0, 140.0], btype="bandpass", fs=sr, output="sos"), M)
    senv = np.sqrt(np.mean(sub_sig[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    sub_crest = 20.0 * math.log10(float(np.percentile(senv, 98)) / (float(np.median(senv)) + 1e-12))

    hm_sig = signal.sosfilt(signal.butter(4, [1500.0, min(5500.0, sr * 0.4)], btype="bandpass", fs=sr, output="sos"), M)
    henv = np.sqrt(np.mean(hm_sig[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    hm_crest = 20.0 * math.log10(float(np.percentile(henv, 95)) / (float(np.percentile(henv, 25)) + 1e-12))

    if sub_r < -10.5 and mid_r > -6.5:
        return "acoustic"
    if sub_crest >= 18.0 and env_crest >= 8.5 and side_mid <= -8.0:
        return "hiphop"
    if side_mid <= -7.2 and hm_crest >= 10.0 and sub_r <= -4.8:
        return "rock"
    return "electronic"


def detect_profile_from_stems(stems, sr=48000, orig=None):
    """
    Auto-detect the acoustic/stem-dominance archetype from stems (or stereo fallback):
      - 'acoustic':    Unplugged / orchestral / jazz / piano-vocal (quiet drums & synth)
      - 'rock':        Guitar-led live band (Rock, Metal, Indie, Punk, Country, Acoustic Band)
      - 'hiphop':      Vocal/Drum/Bass-led mix where 2-16 kHz is dominated by Vocals+Drums over Synth
                       (Hip-Hop, Trap, R&B, Vocal Pop, Soul, Funk, Afrobeats, Reggaeton)
      - 'vocal-dance': Vocal-led electronic mix where Vocals carry stronger energy than Synth/Keys
                       while Synth/Keys remain active (Progressive House, Vocal EDM, Dance-Pop, Electropop)
      - 'electronic':  Synth-led mix (EDM, House, Techno, Trance, Synthpop, Ambient, Future Bass)
    """
    if not stems:
        return detect_profile_from_stereo(orig, sr=sr) if orig is not None else "electronic"

    hi_cut = min(16000.0, sr * 0.44)
    sos_hi = signal.butter(3, [2000.0, hi_cut], btype="bandpass", fs=sr, output="sos")

    def group_rms_db(keywords, high_band=False):
        ks = [k for k in stems if any(w in k.lower() for w in keywords)]
        if not ks:
            return -99.0
        e = 0.0
        for k in ks:
            s = stems[k]
            if high_band:
                m = 0.5 * (s[:, 0] + s[:, 1])
                mh = signal.sosfilt(sos_hi, m)
                e += float(np.mean(mh ** 2))
            else:
                e += float(np.mean(s ** 2))
        return 10.0 * math.log10(e + 1e-20)

    gtr_db = group_rms_db(("guitar",))
    syn_db = group_rms_db(("synth",))
    kbd_db = group_rms_db(("key", "piano"))
    str_db = group_rms_db(("string", "orchestr", "horn", "brass", "woodwind"))
    drm_db = group_rms_db(("drum",))
    organic_db = group_rms_db(("vocal", "vox", "key", "piano", "string", "guitar", "other"))
    str_kbd_db = 10.0 * math.log10(10.0 ** (str_db / 10.0) + 10.0 ** (kbd_db / 10.0) + 1e-20)
    elec_db = 10.0 * math.log10(10.0 ** (syn_db / 10.0) + 10.0 ** (kbd_db / 10.0) + 1e-20)
    band_db = group_rms_db(("drum", "perc", "vocal", "vox"))

    if (drm_db < -34.0 and syn_db < -32.0 and organic_db > -36.0) or (
        str_kbd_db > -34.0 and str_kbd_db >= drm_db + 8.0 and str_kbd_db >= syn_db + 8.0 and gtr_db < str_kbd_db + 2.0
    ):
        return "acoustic"

    if gtr_db > -40.0 and gtr_db >= syn_db + 3.0 and gtr_db >= elec_db + 2.0:
        return "rock"
    if gtr_db > -36.0 and band_db > syn_db + 10.0:
        return "rock"

    syn_hi_db = group_rms_db(("synth",), high_band=True)
    elec_hi_db = group_rms_db(("synth", "key", "piano"), high_band=True)
    band_hi_db = group_rms_db(("drum", "perc", "vocal", "vox"), high_band=True)
    if band_db > -34.0 and (
        (band_hi_db >= elec_hi_db + 12.0 and band_db >= elec_db + 6.0)
        or (syn_db < -31.0 and band_hi_db >= syn_hi_db + 12.0 and band_db >= syn_db + 8.0)
    ):
        return "hiphop"

    vox_db = group_rms_db(("vocal", "vox"))
    vox_hi_db = group_rms_db(("vocal", "vox"), high_band=True)
    if vox_db > -30.0 and vox_db >= elec_db and vox_hi_db >= elec_hi_db + 3.0 and band_db >= elec_db + 2.8:
        return "vocal-dance"
    return "electronic"


def select_auto_audition_ranges(orig, sr, stems=None, target_name=None, clip_s=14.0):
    """Automatically pick 2-3 revealing audition ranges: exposed intro, hook, and densest chorus."""
    N = len(orig)
    dur = N / sr
    if dur <= clip_s * 1.5:
        return [(0.0, round(dur, 1))]

    step_s = 5.0
    win = int(round(clip_s * sr))
    step = int(round(step_s * sr))
    starts = list(range(0, max(1, N - win), step))
    if not starts:
        return [(0.0, round(min(clip_s, dur), 1))]

    mix_db = np.array([20.0 * math.log10(float(np.sqrt(np.mean(orig[s:s + win] ** 2))) + 1e-12) for s in starts])
    ts = np.array([s / sr for s in starts])

    peak_mix = float(np.max(mix_db))
    early_mask = (ts >= 4.0) & (ts <= max(20.0, dur * 0.25)) & (mix_db > peak_mix - 18.0)
    idx_intro = int(np.where(early_mask)[0][0]) if np.any(early_mask) else min(1, len(starts) - 1)
    t_intro = float(ts[idx_intro])

    if stems and target_name and target_name in stems:
        xs = stems[target_name]
        syn_db = np.array([20.0 * math.log10(float(np.sqrt(np.mean(xs[s:s + win] ** 2))) + 1e-12) for s in starts])
        vox_keys = [k for k in stems if "lead" in k.lower() or "vocal" in k.lower()]
        if vox_keys:
            xv = stems[vox_keys[0]]
            vox_db = np.array([20.0 * math.log10(float(np.sqrt(np.mean(xv[s:s + win] ** 2))) + 1e-12) for s in starts])
            hook_score = syn_db - 0.35 * np.maximum(vox_db, -45.0)
        else:
            hook_score = syn_db
    else:
        hook_score = mix_db.copy()

    far_from_intro = np.abs(ts - t_intro) >= (clip_s + 6.0)
    t_hook = float(ts[int(np.where(far_from_intro)[0][int(np.argmax(hook_score[far_from_intro]))])]) if np.any(far_from_intro) else None

    far_both = np.abs(ts - t_intro) >= (clip_s + 6.0)
    if t_hook is not None:
        far_both = far_both & (np.abs(ts - t_hook) >= (clip_s + 6.0))
    t_chorus = float(ts[int(np.where(far_both)[0][int(np.argmax(mix_db[far_both]))])]) if np.any(far_both) else None

    chosen = sorted([t for t in [t_intro, t_hook, t_chorus] if t is not None])
    return [(round(t, 1), round(min(dur, t + clip_s), 1)) for t in chosen]


def read_stems_folder(orig, sr, stems_dir, target_keyword=None):
    """Load and validate all WAV stems matching orig shape/sample rate."""
    files = sorted(glob.glob(os.path.join(stems_dir, "*.wav")))
    if not files:
        raise FileNotFoundError(f"No .wav stems found in {stems_dir}")

    stems = {}
    for f in files:
        x, s = sf.read(f, dtype="float64")
        if x.ndim == 1:
            x = np.stack([x, x], axis=1)
        if s != sr or len(x) != len(orig):
            raise ValueError(f"Stem {os.path.basename(f)} shape/sr mismatch: {x.shape}@{s} vs {orig.shape}@{sr}")
        stems[os.path.basename(f)] = x

    if target_keyword and target_keyword.lower() != "auto":
        matches = [k for k in stems if target_keyword.lower() in k.lower()]
    else:
        matches = []

    if matches:
        target_name = matches[0]
    else:
        non_core = [k for k in stems if not any(w in k.lower() for w in ("vocal", "vox", "drum", "bass", "perc"))]
        pool = non_core if non_core else list(stems.keys())
        target_name = max(pool, key=lambda k: float(np.mean(stems[k] ** 2)))
        if target_keyword and target_keyword.lower() != "auto":
            print(f"  Note: no stem matched '{target_keyword}'; auto-selected loudest melodic stem: {target_name}")

    drums_matches = [k for k in stems if "drum" in k.lower()]
    drums_stereo = stems[drums_matches[0]] if drums_matches else None
    return stems, target_name, drums_stereo


def split_stems_wiener(orig, sr, stems, target_name, power=2.5):
    """87.5%-overlap exact additive 2-way complex Wiener split (orig == xs + xb to ~1e-15)."""
    x_syn = stems[target_name]
    leak_names, vocal_names, other_names = [], [], []
    for k, v in stems.items():
        if k == target_name:
            continue
        if "vocal" in k.lower() or "vox" in k.lower():
            vocal_names.append(k)
            continue
        r = float(np.corrcoef(x_syn[:, 0], v[:, 0])[0, 1]) if (np.std(x_syn[:, 0]) > 1e-7 and np.std(v[:, 0]) > 1e-7) else 0.0
        if r > 0.35:
            leak_names.append((k, r))
        else:
            other_names.append(k)

    print(f"  Target stem: {target_name}")
    if leak_names:
        print(f"  Correlated bleed stem(s) projected cleanly: {[(n, round(r, 3)) for n, r in leak_names]}")
    if vocal_names:
        print(f"  Vocal-protected stem(s) (1.4x guard): {vocal_names}")

    x_leak = sum(stems[n] for n, _ in leak_names) if leak_names else np.zeros_like(orig)
    x_voc = sum(stems[n] for n in vocal_names) if vocal_names else np.zeros_like(orig)
    x_other = sum(stems[n] for n in other_names) if other_names else np.zeros_like(orig)

    n_fft, hop = 2048, 256
    win = signal.windows.hann(n_fft, sym=False)
    out_s = np.zeros_like(orig)
    out_b = np.zeros_like(orig)
    for ch in range(2):
        _, _, X = signal.stft(orig[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        _, _, S = signal.stft(x_syn[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        _, _, K = signal.stft(x_leak[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        _, _, V = signal.stft(x_voc[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        _, _, O = signal.stft(x_other[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)

        num = np.conj(S) * K
        den = (np.abs(S) ** 2) + 1e-12
        ker = np.ones((1, 7)) / 7.0
        alpha = signal.convolve2d(num, ker, mode="same") / (signal.convolve2d(den, ker, mode="same") + 1e-12)
        proj = np.clip(np.real(alpha), 0.0, 1.45)
        S_tot = S + proj * S
        O_tot = O + (K - proj * S) + 1.4 * V

        pS = np.abs(S_tot) ** power
        pO = np.abs(O_tot) ** power
        M = pS / (pS + pO + 1e-12)
        M = signal.convolve2d(M, np.ones((3, 5)) / 15.0, mode="same")
        freqs = np.linspace(0.0, sr / 2.0, X.shape[0])
        hp = np.clip((freqs - 90.0) / 70.0, 0.0, 1.0)[:, None]
        M *= hp

        _, xs = signal.istft(M * X, sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        _, xb = signal.istft((1.0 - M) * X, sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        out_s[:, ch] = xs[:len(orig)]
        out_b[:, ch] = xb[:len(orig)]

    err = float(np.max(np.abs((out_s + out_b) - orig)))
    print(f"  Exact 87.5%-overlap Wiener sum error vs original: {err:.2e}")
    return out_s, out_b


def split_4way_wiener(orig, sr, stems, power=2.4):
    """Exact additive 4-way 87.5%-overlap Wiener partition: Vocals + Drums + Guitar + Rest == orig."""
    vox_k = [k for k in stems if "vocal" in k.lower() or "vox" in k.lower()]
    drm_k = [k for k in stems if "drum" in k.lower() or "perc" in k.lower()]
    gtr_k = [k for k in stems if "guitar" in k.lower()]
    used = set(vox_k + drm_k + gtr_k)
    rest_k = [k for k in stems if k not in used]

    x_v = sum(stems[k] for k in vox_k) if vox_k else np.zeros_like(orig)
    x_d = sum(stems[k] for k in drm_k) if drm_k else np.zeros_like(orig)
    x_g = sum(stems[k] for k in gtr_k) if gtr_k else np.zeros_like(orig)
    x_r = sum(stems[k] for k in rest_k) if rest_k else np.zeros_like(orig)

    print(f"  4-way partition -> Vocals: {vox_k} | Drums: {drm_k} | Guitar: {gtr_k} | Rest: {rest_k}")

    n_fft, hop = 2048, 256
    win = signal.windows.hann(n_fft, sym=False)
    out = [np.zeros_like(orig) for _ in range(4)]
    for ch in range(2):
        _, _, X = signal.stft(orig[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        Zs = [signal.stft(s[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)[2] for s in (x_v, x_d, x_g, x_r)]
        Ps = [np.abs(Z) ** power for Z in Zs]
        Ptot = sum(Ps) + 1e-12
        Ms = [signal.convolve2d(P / Ptot, np.ones((3, 5)) / 15.0, mode="same") for P in Ps]
        Msum = sum(Ms) + 1e-12
        Ms = [M / Msum for M in Ms]

        freqs = np.linspace(0.0, sr / 2.0, X.shape[0])
        hp = np.clip((freqs - 85.0) / 65.0, 0.0, 1.0)[:, None]
        sub_leak = Ms[0] * (1.0 - hp) + Ms[2] * (1.0 - hp)
        Ms[0] *= hp
        Ms[2] *= hp
        dr_share = Ms[1] / (Ms[1] + Ms[3] + 1e-12)
        Ms[1] += sub_leak * dr_share
        Ms[3] += sub_leak * (1.0 - dr_share)

        for i in range(4):
            _, sig = signal.istft(Ms[i] * X, sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
            out[i][:, ch] = sig[:len(orig)]

    err = float(np.max(np.abs((out[0] + out[1] + out[2] + out[3]) - orig)))
    print(f"  Exact 4-way Wiener sum error vs original: {err:.2e}")
    return out[0], out[1], out[2], out[3]


def split_4way_hiphop_wiener(orig, sr, stems, power=2.4):
    """Exact additive 4-way 87.5%-overlap Wiener partition: Vocals + Drums + Bass + Melodic == orig."""
    vox_k = [k for k in stems if "vocal" in k.lower() or "vox" in k.lower()]
    drm_k = [k for k in stems if "drum" in k.lower() or "perc" in k.lower()]
    bas_k = [k for k in stems if "bass" in k.lower()]
    used = set(vox_k + drm_k + bas_k)
    mel_k = [k for k in stems if k not in used]

    x_v = sum(stems[k] for k in vox_k) if vox_k else np.zeros_like(orig)
    x_d = sum(stems[k] for k in drm_k) if drm_k else np.zeros_like(orig)
    x_b = sum(stems[k] for k in bas_k) if bas_k else np.zeros_like(orig)
    x_m = sum(stems[k] for k in mel_k) if mel_k else np.zeros_like(orig)

    print(f"  4-way hip-hop partition -> Vocals: {vox_k} | Drums: {drm_k} | Bass: {bas_k} | Melodic: {mel_k}")

    n_fft, hop = 2048, 256
    win = signal.windows.hann(n_fft, sym=False)
    out = [np.zeros_like(orig) for _ in range(4)]
    for ch in range(2):
        _, _, X = signal.stft(orig[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        Zs = [signal.stft(s[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)[2] for s in (x_v, x_d, x_b, x_m)]
        Ps = [np.abs(Z) ** power for Z in Zs]
        Ptot = sum(Ps) + 1e-12
        Ms = [signal.convolve2d(P / Ptot, np.ones((3, 5)) / 15.0, mode="same") for P in Ps]
        Msum = sum(Ms) + 1e-12
        Ms = [M / Msum for M in Ms]

        freqs = np.linspace(0.0, sr / 2.0, X.shape[0])
        hp = np.clip((freqs - 85.0) / 65.0, 0.0, 1.0)[:, None]
        sub_leak = Ms[0] * (1.0 - hp) + Ms[3] * (1.0 - hp)
        Ms[0] *= hp
        Ms[3] *= hp
        dr_share = Ms[1] / (Ms[1] + Ms[2] + 1e-12)
        Ms[1] += sub_leak * dr_share
        Ms[2] += sub_leak * (1.0 - dr_share)

        for i in range(4):
            _, sig = signal.istft(Ms[i] * X, sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
            out[i][:, ch] = sig[:len(orig)]

    err = float(np.max(np.abs((out[0] + out[1] + out[2] + out[3]) - orig)))
    print(f"  Exact 4-way hip-hop Wiener sum error vs original: {err:.2e}")
    return out[0], out[1], out[2], out[3]


def split_4way_acoustic_wiener(orig, sr, stems, power=2.4):
    """Exact additive 4-way 87.5%-overlap Wiener partition: Vocals + Keys/Strings + Acoustic/Other + Bass/Perc == orig."""
    vox_k = [k for k in stems if "vocal" in k.lower() or "vox" in k.lower()]
    ks_k = [k for k in stems if any(w in k.lower() for w in ("key", "piano", "string", "orchestr", "horn", "brass", "woodwind"))]
    bp_k = [k for k in stems if any(w in k.lower() for w in ("bass", "drum", "perc"))]
    used = set(vox_k + ks_k + bp_k)
    ao_k = [k for k in stems if k not in used]

    x_v = sum(stems[k] for k in vox_k) if vox_k else np.zeros_like(orig)
    x_k = sum(stems[k] for k in ks_k) if ks_k else np.zeros_like(orig)
    x_a = sum(stems[k] for k in ao_k) if ao_k else np.zeros_like(orig)
    x_b = sum(stems[k] for k in bp_k) if bp_k else np.zeros_like(orig)

    print(f"  4-way acoustic partition -> Vocals: {vox_k} | Keys/Strings: {ks_k} | Acoustic/Other: {ao_k} | Bass/Perc: {bp_k}")

    n_fft, hop = 2048, 256
    win = signal.windows.hann(n_fft, sym=False)
    out = [np.zeros_like(orig) for _ in range(4)]
    for ch in range(2):
        _, _, X = signal.stft(orig[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        Zs = [signal.stft(s[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)[2] for s in (x_v, x_k, x_a, x_b)]
        Ps = [np.abs(Z) ** power for Z in Zs]
        Ptot = sum(Ps) + 1e-12
        Ms = [signal.convolve2d(P / Ptot, np.ones((3, 5)) / 15.0, mode="same") for P in Ps]
        Msum = sum(Ms) + 1e-12
        Ms = [M / Msum for M in Ms]

        freqs = np.linspace(0.0, sr / 2.0, X.shape[0])
        hp = np.clip((freqs - 80.0) / 60.0, 0.0, 1.0)[:, None]
        sub_leak = Ms[0] * (1.0 - hp)
        Ms[0] *= hp
        low_tot = Ms[1] + Ms[2] + Ms[3] + 1e-12
        for j in (1, 2, 3):
            Ms[j] += sub_leak * (Ms[j] / low_tot)

        for i in range(4):
            _, sig = signal.istft(Ms[i] * X, sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
            out[i][:, ch] = sig[:len(orig)]

    err = float(np.max(np.abs((out[0] + out[1] + out[2] + out[3]) - orig)))
    print(f"  Exact 4-way acoustic Wiener sum error vs original: {err:.2e}")
    return out[0], out[1], out[2], out[3]


def adaptive_stem_scale(stem, orig, ref_rel_db=-6.0, lo=0.80, hi=1.18):
    """
    Smoothly scale per-stem saturation/ambience intensity by the stem's share of total mix energy.
    Hybrid mixes with a dominant stem get slightly stronger naturalization (up to 1.18x), while
    quiet background stems ease down (to 0.80x) to avoid over-processing. Pure archetype tracks
    sit near 1.00x.
    """
    mix_e = float(np.mean(orig ** 2)) + 1e-20
    st_e = float(np.mean(stem ** 2)) + 1e-20
    rel_db = 10.0 * math.log10(st_e / mix_e)
    return float(np.clip(1.0 + 0.025 * (rel_db - ref_rel_db), lo, hi))


def peaking_eq(x, sr, fc, q, gain_db):
    """RBJ minimum-phase biquad peaking EQ."""
    if fc >= sr * 0.45:
        return x
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    alpha = math.sin(w0) / (2.0 * q)
    cw = math.cos(w0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cw
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cw
    a2 = 1.0 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return signal.lfilter(b, a, x, axis=0)


def elliptical_sub_mono_and_ms_bloom(x, sr, sub_hz=100.0, side_lift_db=0.70, bloom_hp_hz=320.0):
    """Elliptical mastering filter: tightens sub (<sub_hz Side -8 dB) and adds clean Side bloom (>bloom_hp_hz)."""
    M = 0.5 * (x[:, 0] + x[:, 1])
    S = 0.5 * (x[:, 0] - x[:, 1])
    S_sub = signal.sosfiltfilt(signal.butter(4, sub_hz, btype="lowpass", fs=sr, output="sos"), S)
    S_hi = signal.sosfiltfilt(signal.butter(4, bloom_hp_hz, btype="highpass", fs=sr, output="sos"), S)
    S_mid = S - S_sub - S_hi
    S_out = (10.0 ** (-8.0 / 20.0)) * S_sub + S_mid + (10.0 ** (side_lift_db / 20.0)) * S_hi
    return np.stack([M + S_out, M - S_out], axis=1)


def make_diffused_stereo_ir(sr, rt60_s=0.35, predelay_ms=15.0, hp_hz=250.0, lp_hz=7500.0, seed=101):
    """Build a dense, smooth, zero-ringing stereo studio room/plate IR."""
    rng = np.random.default_rng(seed)
    n_ir = int(round(rt60_s * 1.4 * sr))
    n_pre = int(round(predelay_ms * sr / 1000.0))
    t = np.arange(n_ir, dtype=np.float64) / sr
    env = np.exp(-6.9078 * t / max(rt60_s, 0.05))
    n_fade = max(1, int(round(0.006 * sr)))
    env[:n_fade] *= 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, n_fade)))

    ir = np.zeros((n_pre + n_ir, 2), dtype=np.float64)
    hi_cut = min(lp_hz, sr * 0.44)
    sos_bp = signal.butter(3, [hp_hz, hi_cut], btype="bandpass", fs=sr, output="sos")
    sos_lo = signal.butter(2, hi_cut * 0.5, btype="lowpass", fs=sr, output="sos")
    for ch in range(2):
        noise = rng.standard_normal(n_ir) * env
        noise_lo = signal.sosfilt(sos_lo, noise)
        blend = np.exp(-3.5 * t / max(rt60_s, 0.05))
        shaped = signal.sosfilt(sos_bp, blend * noise + (1.0 - blend) * noise_lo)
        ir[n_pre:, ch] = shaped
    norm = np.sqrt(np.mean(np.sum(ir ** 2, axis=0))) + 1e-12
    ir /= norm
    return ir


def apply_stereo_ir(x, ir, wet=0.06):
    y = np.empty_like(x)
    N = len(x)
    for ch in range(2):
        conv = signal.fftconvolve(x[:, ch], ir[:, ch], mode="full")[:N]
        y[:, ch] = x[:, ch] + wet * conv
    return y


def oversampled_class_a_sat(x, sr, drive=1.45, asym=0.035, wet=0.22, hp_protect_hz=120.0, ms_mode=False, os_factor=8):
    """Oversampled (default 8x / 384 kHz) Class-A asymmetric triode/tape saturation with sub-bass protection."""
    N = len(x)
    if hp_protect_hz and hp_protect_hz > 25.0:
        sos_lp = signal.butter(4, hp_protect_hz, btype="lowpass", fs=sr, output="sos")
        x_lo = signal.sosfiltfilt(sos_lp, x, axis=0)
        x_hi = x - x_lo
    else:
        x_lo = None
        x_hi = x

    if ms_mode:
        work = np.stack([0.5 * (x_hi[:, 0] + x_hi[:, 1]), 0.5 * (x_hi[:, 0] - x_hi[:, 1])], axis=1)
        drives = (drive, 1.0 + (drive - 1.0) * 0.65)
        asyms = (asym, asym * 0.5)
        wets = (wet, wet * 0.75)
    else:
        work = x_hi
        drives = (drive, drive)
        asyms = (asym, asym)
        wets = (wet, wet)

    out_hi = np.empty_like(work)
    blk, pad = 262144, 1024
    for s0 in range(0, N, blk):
        s1 = min(N, s0 + blk)
        a, b = max(0, s0 - pad), min(N, s1 + pad)
        seg = work[a:b]
        o0 = s0 - a
        o1 = o0 + (s1 - s0)
        for ch in range(2):
            pk = max(float(np.max(np.abs(seg[:, ch]))), 1e-4)
            d, ay, wt = drives[ch], asyms[ch], wets[ch]
            norm = math.tanh(d)
            up = signal.resample_poly(seg[:, ch] / pk, os_factor, 1)
            sat = np.tanh(d * up + ay * (up ** 2)) / norm
            dn = signal.resample_poly(sat, 1, os_factor)[:len(seg)] * pk
            out_hi[s0:s1, ch] = (1.0 - wt) * seg[o0:o1, ch] + wt * dn[o0:o1]

    if ms_mode:
        out_hi = np.stack([out_hi[:, 0] + out_hi[:, 1], out_hi[:, 0] - out_hi[:, 1]], axis=1)

    sos_dc = signal.butter(2, 20.0, btype="highpass", fs=sr, output="sos")
    out_hi = signal.sosfiltfilt(sos_dc, out_hi, axis=0)
    return (x_lo + out_hi) if x_lo is not None else out_hi


def lanczos_resample_variable(x_ch, read_pos, a_lz=4):
    """Exact windowed-sinc Lanczos-a variable delay/resampling (zero treble loss)."""
    N_in = len(x_ch)
    N_out = len(read_pos)
    ks = np.arange(-a_lz + 1, a_lz + 1, dtype=np.int64)
    out = np.empty(N_out, dtype=np.float64)
    blk = 250000
    for s0 in range(0, N_out, blk):
        s1 = min(N_out, s0 + blk)
        rp = read_pos[s0:s1]
        i0 = np.floor(rp).astype(np.int64)
        frac = rp - i0
        dx = frac[:, None] - ks[None, :]
        w = np.sinc(dx) * np.sinc(dx / a_lz)
        w /= (np.sum(w, axis=1, keepdims=True) + 1e-12)
        idxs = np.clip(i0[:, None] + ks[None, :], 0, N_in - 1)
        out[s0:s1] = np.sum(x_ch[idxs] * w, axis=1)
    return out


def time_domain_bbd_chorus_hq(x, sr, hp_hz=900.0, base_ms=6.2, depth_ms=1.8, rate_hz=0.34, wet=0.14, a_lz=6, lp_cap=14500.0):
    """Pure time-domain quadrature Juno-style BBD stereo chorus using Lanczos-a sinc interpolation."""
    N = len(x)
    sos_hp = signal.butter(4, hp_hz, btype="highpass", fs=sr, output="sos")
    x_hi = signal.sosfiltfilt(sos_hp, x, axis=0)
    t = np.arange(N, dtype=np.float64)
    d_L = (base_ms + depth_ms * np.sin(2.0 * np.pi * rate_hz * (t / sr))) * (sr / 1000.0)
    d_R = (base_ms + depth_ms * np.cos(2.0 * np.pi * rate_hz * (t / sr))) * (sr / 1000.0)
    y_L = lanczos_resample_variable(x_hi[:, 0], np.clip(t - d_L, 0.0, N - 1.001), a_lz=a_lz)
    y_R = lanczos_resample_variable(x_hi[:, 1], np.clip(t - d_R, 0.0, N - 1.001), a_lz=a_lz)
    y_ch = np.stack([y_L, y_R], axis=1)
    lp_hz = min(lp_cap, sr * 0.44)
    sos_lp = signal.butter(2, lp_hz, btype="lowpass", fs=sr, output="sos")
    y_ch = signal.sosfiltfilt(sos_lp, y_ch, axis=0)
    return x + wet * y_ch


def reamp_stem_time_domain(xs, sr, bpm, os_factor=8):
    """Electronic profile isolated target-stem Hi-Fi re-amp (8x Class-A + Lanczos-6 BBD chorus)."""
    s = oversampled_class_a_sat(xs, sr, drive=1.52, asym=0.036, wet=0.26, hp_protect_hz=120.0, ms_mode=True, os_factor=os_factor)
    s = time_domain_bbd_chorus_hq(s, sr, hp_hz=900.0, base_ms=6.2, depth_ms=1.8, rate_hz=0.34, wet=0.13, a_lz=6, lp_cap=14500.0)
    d1 = int(round(sr * (60.0 / bpm) * 0.5))
    d2 = int(round(sr * (60.0 / bpm) * 0.75))
    if d2 < len(s):
        del_sig = np.zeros_like(s)
        del_sig[d1:, 0] += s[:-d1, 1]
        del_sig[d2:, 1] += s[:-d2, 0]
        sos_dlp = signal.butter(2, 2800.0, btype="lowpass", fs=sr, output="sos")
        del_sig = signal.sosfiltfilt(sos_dlp, del_sig, axis=0)
        s = s + 0.042 * del_sig
    s *= np.sqrt(np.mean(xs ** 2)) / (np.sqrt(np.mean(s ** 2)) + 1e-12)
    return s


def parallel_tape_drum_crush(xd, sr, wet=0.20, os_factor=8):
    """New York parallel compressed + oversampled tape-saturated drum bus."""
    mono = 0.5 * (xd[:, 0] + xd[:, 1])
    env = np.sqrt(np.maximum(signal.sosfilt(signal.butter(2, 14.0, btype="lowpass", fs=sr, output="sos"), mono ** 2), 1e-12))
    thr = float(np.percentile(env, 65)) + 1e-6
    gain = np.maximum(env / thr, 1.0) ** (1.0 / 3.5 - 1.0)
    gain = signal.sosfilt(signal.butter(2, 22.0, btype="lowpass", fs=sr, output="sos"), gain)
    comp = xd * gain[:, None]
    comp = oversampled_class_a_sat(comp, sr, drive=1.85, asym=0.035, wet=0.45, hp_protect_hz=100.0, ms_mode=True, os_factor=os_factor)
    comp = signal.sosfiltfilt(signal.butter(2, min(10500.0, sr * 0.42), btype="lowpass", fs=sr, output="sos"), comp, axis=0)
    comp *= np.sqrt(np.mean(xd ** 2)) / (np.sqrt(np.mean(comp ** 2)) + 1e-12)
    return (1.0 - wet) * xd + wet * comp


def guitar_4x12_cab_chain(xg, sr, os_factor=8, scale=1.0):
    """Minimum-phase 4x12 speaker cabinet curve (7.8 kHz cone rolloff) + Class-A tube warmth."""
    y = peaking_eq(xg, sr, 118.0, 1.4, +1.2)
    y = peaking_eq(y, sr, 420.0, 1.2, -1.2)
    y = peaking_eq(y, sr, 2350.0, 1.3, +1.6)
    y = peaking_eq(y, sr, 4300.0, 2.2, -2.0)
    y = signal.sosfiltfilt(signal.butter(3, min(7800.0, sr * 0.40), btype="lowpass", fs=sr, output="sos"), y, axis=0)
    y = oversampled_class_a_sat(y, sr, drive=1.0 + 0.82 * scale, asym=0.050, wet=min(0.45, 0.34 * scale), hp_protect_hz=115.0, ms_mode=True, os_factor=os_factor)
    y = time_domain_bbd_chorus_hq(y, sr, hp_hz=900.0, base_ms=5.5, depth_ms=1.4, rate_hz=0.31, wet=0.09, a_lz=4, lp_cap=13500.0)
    return y


def u47_rock_vocal_chain(xv, sr, os_factor=8, scale=1.0):
    """Dynamic de-ess + U47/Neve tone shaping + oversampled tube preamp + 5% studio vocal plate."""
    sos_sib = signal.butter(3, [6500.0, min(11500.0, sr * 0.44)], btype="bandpass", fs=sr, output="sos")
    sib = signal.sosfiltfilt(sos_sib, xv, axis=0)
    env = np.sqrt(np.maximum(signal.sosfiltfilt(signal.butter(2, 28.0, btype="lowpass", fs=sr, output="sos"),
                                                np.mean(sib ** 2, axis=1)), 1e-12))
    thr = float(np.percentile(env, 76)) + 1e-6
    att = np.clip((env / thr) ** -0.45, 0.55, 1.0)[:, None]
    y = (xv - sib) + sib * att

    y = peaking_eq(y, sr, 220.0, 1.0, +0.6)
    y = peaking_eq(y, sr, 2000.0, 1.2, +0.7)
    y = peaking_eq(y, sr, 3850.0, 1.5, -1.0)
    y = peaking_eq(y, sr, 9600.0, 1.2, -1.3)
    y = oversampled_class_a_sat(y, sr, drive=1.0 + 0.48 * scale, asym=0.052, wet=min(0.38, 0.28 * scale), hp_protect_hz=150.0, ms_mode=False, os_factor=os_factor)
    plate_ir = make_diffused_stereo_ir(sr, rt60_s=0.36, predelay_ms=18.0, hp_hz=420.0, lp_hz=8500.0, seed=101)
    y = apply_stereo_ir(y, plate_ir, wet=0.050 * scale)
    y = analog_allpass_cascade(y, sr, freqs_L=(2900.0, 6100.0, 10400.0), freqs_R=(3250.0, 6650.0, 11300.0), q=0.68)
    return y


def reamp_stems_rock(orig, sr, stems, os_factor=8):
    """Rock profile 4-way Wiener partition + energy-adaptive 8x-oversampled per-stem studio chains."""
    xv, xd, xg, xr = split_4way_wiener(orig, sr, stems)

    if np.std(xv) > 1e-6:
        sv = adaptive_stem_scale(xv, orig, ref_rel_db=-6.5)
        v_proc = u47_rock_vocal_chain(xv, sr, os_factor=os_factor, scale=sv)
        v_proc *= np.sqrt(np.mean(xv ** 2)) / (np.sqrt(np.mean(v_proc ** 2)) + 1e-12)
    else:
        v_proc = xv

    if np.std(xd) > 1e-6:
        sd = adaptive_stem_scale(xd, orig, ref_rel_db=-4.5)
        d_proc = parallel_tape_drum_crush(xd, sr, wet=min(0.28, 0.20 * sd), os_factor=os_factor)
        room_ir = make_diffused_stereo_ir(sr, rt60_s=0.30, predelay_ms=10.0, hp_hz=250.0, lp_hz=9200.0, seed=202)
        d_proc = apply_stereo_ir(d_proc, room_ir, wet=0.065 * sd)
        d_proc = analog_allpass_cascade(d_proc, sr, freqs_L=(4200.0, 7800.0, 12400.0), freqs_R=(4650.0, 8500.0, 13300.0), q=0.70)
        d_proc *= np.sqrt(np.mean(xd ** 2)) / (np.sqrt(np.mean(d_proc ** 2)) + 1e-12)
    else:
        d_proc = xd

    if np.std(xg) > 1e-6:
        sg = adaptive_stem_scale(xg, orig, ref_rel_db=-7.5)
        g_proc = guitar_4x12_cab_chain(xg, sr, os_factor=os_factor, scale=sg)
        g_proc *= np.sqrt(np.mean(xg ** 2)) / (np.sqrt(np.mean(g_proc ** 2)) + 1e-12)
    else:
        g_proc = xg

    if np.std(xr) > 1e-6:
        sr_s = adaptive_stem_scale(xr, orig, ref_rel_db=-9.0)
        r_proc = signal.sosfiltfilt(signal.butter(4, min(5200.0, sr * 0.35), btype="lowpass", fs=sr, output="sos"), xr, axis=0)
        r_proc = oversampled_class_a_sat(r_proc, sr, drive=1.0 + 0.40 * sr_s, asym=0.028, wet=min(0.30, 0.22 * sr_s), hp_protect_hz=120.0, ms_mode=False, os_factor=os_factor)
        r_proc *= np.sqrt(np.mean(xr ** 2)) / (np.sqrt(np.mean(r_proc ** 2)) + 1e-12)
    else:
        r_proc = xr

    return v_proc + d_proc + g_proc + r_proc


def hiphop_vocal_chain(xv, sr, os_factor=8, scale=1.0):
    """Upfront dry hip-hop/R&B vocal chain: gentle dynamic de-ess + C800G/Neve tone + 8x tube + tight 3.4% plate."""
    sos_sib = signal.butter(3, [6500.0, min(11200.0, sr * 0.44)], btype="bandpass", fs=sr, output="sos")
    sib = signal.sosfiltfilt(sos_sib, xv, axis=0)
    env = np.sqrt(np.maximum(signal.sosfiltfilt(signal.butter(2, 30.0, btype="lowpass", fs=sr, output="sos"),
                                                np.mean(sib ** 2, axis=1)), 1e-12))
    thr = float(np.percentile(env, 80)) + 1e-6
    att = np.clip((env / thr) ** -0.35, 0.68, 1.0)[:, None]
    y = (xv - sib) + sib * att

    y = peaking_eq(y, sr, 200.0, 1.0, +0.5)
    y = peaking_eq(y, sr, 2400.0, 1.1, +0.6)
    y = peaking_eq(y, sr, 3900.0, 1.6, -0.7)
    y = peaking_eq(y, sr, 9500.0, 1.2, -0.4)
    y = oversampled_class_a_sat(y, sr, drive=1.0 + 0.50 * scale, asym=0.052, wet=min(0.36, 0.28 * scale), hp_protect_hz=140.0, ms_mode=False, os_factor=os_factor)
    plate_ir = make_diffused_stereo_ir(sr, rt60_s=0.22, predelay_ms=14.0, hp_hz=450.0, lp_hz=8200.0, seed=401)
    y = apply_stereo_ir(y, plate_ir, wet=0.034 * scale)
    y = analog_allpass_cascade(y, sr, freqs_L=(2800.0, 5900.0, 10200.0), freqs_R=(3150.0, 6500.0, 11100.0), q=0.68)
    return y


def hiphop_drum_chain(xd, sr, os_factor=8, scale=1.0):
    """Punchy MPC/SSL hip-hop drum bus: 22% parallel 8x tape crush (sub-95 protected) + tight booth + HF allpass."""
    mono = 0.5 * (xd[:, 0] + xd[:, 1])
    env = np.sqrt(np.maximum(signal.sosfilt(signal.butter(2, 16.0, btype="lowpass", fs=sr, output="sos"), mono ** 2), 1e-12))
    thr = float(np.percentile(env, 66)) + 1e-6
    gain = np.maximum(env / thr, 1.0) ** (1.0 / 3.4 - 1.0)
    gain = signal.sosfilt(signal.butter(2, 24.0, btype="lowpass", fs=sr, output="sos"), gain)
    comp = xd * gain[:, None]
    comp = oversampled_class_a_sat(comp, sr, drive=1.0 + 0.88 * scale, asym=0.036, wet=0.45, hp_protect_hz=95.0, ms_mode=True, os_factor=os_factor)
    comp = signal.sosfiltfilt(signal.butter(2, min(13500.0, sr * 0.44), btype="lowpass", fs=sr, output="sos"), comp, axis=0)
    comp *= np.sqrt(np.mean(xd ** 2)) / (np.sqrt(np.mean(comp ** 2)) + 1e-12)
    par_wet = min(0.30, 0.22 * scale)
    y = (1.0 - par_wet) * xd + par_wet * comp

    booth_ir = make_diffused_stereo_ir(sr, rt60_s=0.16, predelay_ms=8.0, hp_hz=280.0, lp_hz=9400.0, seed=402)
    y = apply_stereo_ir(y, booth_ir, wet=0.036 * scale)
    y = analog_allpass_cascade(y, sr, freqs_L=(4100.0, 7600.0, 12200.0), freqs_R=(4550.0, 8350.0, 13100.0), q=0.70)
    return y


def hiphop_bass_chain(xb, sr, os_factor=8, scale=1.0):
    """808/sub-safe analog bass: clean 4.5 kHz LP + 8x upper-bass harmonic growl (>95 Hz)."""
    y = signal.sosfiltfilt(signal.butter(4, min(4500.0, sr * 0.35), btype="lowpass", fs=sr, output="sos"), xb, axis=0)
    y = oversampled_class_a_sat(y, sr, drive=1.0 + 0.42 * scale, asym=0.030, wet=min(0.30, 0.22 * scale), hp_protect_hz=95.0, ms_mode=False, os_factor=os_factor)
    return y


def hiphop_melodic_sample_chain(xm, sr, os_factor=8, scale=1.0):
    """Dusty Neve/MPC sample warmth: 8x Class-A saturation + subtle Lanczos-6 BBD stereo width."""
    y = oversampled_class_a_sat(xm, sr, drive=1.0 + 0.65 * scale, asym=0.045, wet=min(0.42, 0.32 * scale), hp_protect_hz=110.0, ms_mode=True, os_factor=os_factor)
    y = time_domain_bbd_chorus_hq(y, sr, hp_hz=650.0, base_ms=5.8, depth_ms=1.6, rate_hz=0.33, wet=min(0.15, 0.11 * scale), a_lz=6, lp_cap=12500.0)
    y = signal.sosfiltfilt(signal.butter(2, min(12500.0, sr * 0.42), btype="lowpass", fs=sr, output="sos"), y, axis=0)
    return y


def reamp_stems_hiphop(orig, sr, stems, os_factor=8):
    """Hip-hop / vocal-drum 4-way Wiener partition + energy-adaptive 8x-oversampled per-stem studio chains."""
    xv, xd, xb, xm = split_4way_hiphop_wiener(orig, sr, stems)

    if np.std(xv) > 1e-6:
        sv = adaptive_stem_scale(xv, orig, ref_rel_db=-5.0)
        v_proc = hiphop_vocal_chain(xv, sr, os_factor=os_factor, scale=sv)
        v_proc *= np.sqrt(np.mean(xv ** 2)) / (np.sqrt(np.mean(v_proc ** 2)) + 1e-12)
    else:
        v_proc = xv

    if np.std(xd) > 1e-6:
        sd = adaptive_stem_scale(xd, orig, ref_rel_db=-3.5)
        d_proc = hiphop_drum_chain(xd, sr, os_factor=os_factor, scale=sd)
        d_proc *= np.sqrt(np.mean(xd ** 2)) / (np.sqrt(np.mean(d_proc ** 2)) + 1e-12)
    else:
        d_proc = xd

    if np.std(xb) > 1e-6:
        sb = adaptive_stem_scale(xb, orig, ref_rel_db=-9.0)
        b_proc = hiphop_bass_chain(xb, sr, os_factor=os_factor, scale=sb)
        b_proc *= np.sqrt(np.mean(xb ** 2)) / (np.sqrt(np.mean(b_proc ** 2)) + 1e-12)
    else:
        b_proc = xb

    if np.std(xm) > 1e-6:
        sm = adaptive_stem_scale(xm, orig, ref_rel_db=-11.5)
        m_proc = hiphop_melodic_sample_chain(xm, sr, os_factor=os_factor, scale=sm)
        m_proc *= np.sqrt(np.mean(xm ** 2)) / (np.sqrt(np.mean(m_proc ** 2)) + 1e-12)
    else:
        m_proc = xm

    return v_proc + d_proc + b_proc + m_proc


def vocal_dance_vocal_chain(xv, sr, os_factor=8, scale=1.0):
    """Upfront, clear vocal-dance vocal chain: peak-only de-ess + 8x triode warmth + clean 2.2% short studio plate."""
    sos_sib = signal.butter(3, [7500.0, min(11500.0, sr * 0.44)], btype="bandpass", fs=sr, output="sos")
    sib = signal.sosfiltfilt(sos_sib, xv, axis=0)
    env = np.sqrt(np.maximum(signal.sosfiltfilt(signal.butter(2, 32.0, btype="lowpass", fs=sr, output="sos"),
                                                np.mean(sib ** 2, axis=1)), 1e-12))
    thr = float(np.percentile(env, 88)) + 1e-6
    att = np.clip((env / thr) ** -0.24, 0.84, 1.0)[:, None]
    y = (xv - sib) + sib * att

    y = oversampled_class_a_sat(
        y, sr, drive=1.0 + 0.42 * scale, asym=0.032, wet=min(0.32, 0.28 * scale),
        hp_protect_hz=150.0, ms_mode=False, os_factor=os_factor
    )
    plate_ir = make_diffused_stereo_ir(sr, rt60_s=0.26, predelay_ms=18.0, hp_hz=450.0, lp_hz=min(7500.0, sr * 0.42), seed=107)
    y = apply_stereo_ir(y, plate_ir, wet=min(0.026, 0.022 * scale))
    return y


def vocal_dance_drum_chain(xd, sr, os_factor=8, scale=1.0):
    """Dry, punchy vocal-dance drum bus: 18% parallel 8x tape (sub-105 Hz protected), zero room haze."""
    mono = 0.5 * (xd[:, 0] + xd[:, 1])
    env = np.sqrt(np.maximum(signal.sosfilt(signal.butter(2, 18.0, btype="lowpass", fs=sr, output="sos"), mono ** 2), 1e-12))
    thr = float(np.percentile(env, 72)) + 1e-6
    gain = np.maximum(env / thr, 1.0) ** (1.0 / 2.5 - 1.0)
    gain = signal.sosfilt(signal.butter(2, 26.0, btype="lowpass", fs=sr, output="sos"), gain)
    comp = xd * gain[:, None]
    comp = oversampled_class_a_sat(
        comp, sr, drive=1.0 + 0.65 * scale, asym=0.028, wet=0.45,
        hp_protect_hz=105.0, ms_mode=True, os_factor=os_factor
    )
    comp *= np.sqrt(np.mean(xd ** 2)) / (np.sqrt(np.mean(comp ** 2)) + 1e-12)
    par_wet = min(0.22, 0.18 * scale)
    return (1.0 - par_wet) * xd + par_wet * comp


def vocal_dance_bass_chain(xb, sr, os_factor=8, scale=1.0):
    """Tight, punchy vocal-dance bass: sub-115 Hz untouched, zero LP smear, clean 8x Class-A warmth."""
    return oversampled_class_a_sat(
        xb, sr, drive=1.0 + 0.38 * scale, asym=0.026, wet=min(0.28, 0.24 * scale),
        hp_protect_hz=115.0, ms_mode=False, os_factor=os_factor
    )


def vocal_dance_melodic_chain(xm, sr, bpm, os_factor=8, scale=1.0):
    """Open, shimmering vocal-dance synth/keys polish: 8x Class-A + >950 Hz Lanczos-6 BBD + clean 2.8% BPM delay."""
    y = oversampled_class_a_sat(
        xm, sr, drive=1.0 + 0.52 * scale, asym=0.034, wet=min(0.36, 0.32 * scale),
        hp_protect_hz=125.0, ms_mode=True, os_factor=os_factor
    )
    y = time_domain_bbd_chorus_hq(
        y, sr, hp_hz=950.0, base_ms=5.9, depth_ms=1.35, rate_hz=0.33,
        wet=min(0.13, 0.11 * scale), a_lz=6, lp_cap=min(16500.0, sr * 0.44)
    )
    delay_s = (60.0 / max(bpm, 60.0)) * 0.5
    dL = int(round(delay_s * sr))
    dR = int(round(delay_s * 1.025 * sr))
    fb = signal.sosfiltfilt(signal.butter(2, [350.0, min(5200.0, sr * 0.42)], btype="bandpass", fs=sr, output="sos"), y, axis=0)
    wet_d = np.zeros_like(y)
    if dL < len(y):
        wet_d[dL:, 0] = fb[:-dL, 1]
    if dR < len(y):
        wet_d[dR:, 1] = fb[:-dR, 0]
    return y + 0.028 * wet_d


# Individual stem processing. Each role has its own wet return and relative RMS budget.
# The source master remains the dry path, even when the stems don't null against it.
_STEM_RECIPES = {
    # role: (effect share, max return RMS / dry RMS, reference level relative to mix)
    "lead":       (0.76, 0.060, -7.0),
    "backing":    (0.55, 0.045, -14.0),
    "drums":      (0.85, 0.070, -6.0),
    "percussion": (0.54, 0.038, -14.0),
    "bass":       (0.78, 0.052, -9.0),
    "guitar":     (0.65, 0.045, -13.0),
    "keys":       (0.58, 0.040, -12.0),
    "strings":    (0.50, 0.032, -16.0),
    "synth":      (0.64, 0.060, -10.0),
    "brass":      (0.54, 0.035, -16.0),
    "other":      (0.35, 0.022, -16.0),
}


def individual_stem_role(name):
    label = os.path.splitext(os.path.basename(name))[0].lower().replace("_", " ")
    for role, pattern in (
        ("backing", r"backing|background|harmony|harmonies|bgv|back vox"),
        ("lead", r"vocal|vox"), ("percussion", r"perc|shaker|tambourine|cymbal|hi.hat"),
        ("drums", r"drum|kick|snare"), ("bass", r"bass|808"),
        ("guitar", r"guitar|gtr"), ("keys", r"keys|keyboard|piano"),
        ("strings", r"string|violin|cello"), ("brass", r"brass|horn|trumpet"),
        ("synth", r"synth|pad|arp"),
    ):
        if re.search(pattern, label):
            return role
    return "other"


def _stem_attacks(x, sr):
    """Find stereo-linked rises against the preceding 32 ms of peak history."""
    hop = max(1, round(sr * 0.001))
    starts = np.arange(0, len(x), hop)
    peaks = np.maximum.reduceat(np.max(np.abs(x), axis=1), starts)
    floor = max(1e-6, 0.015 * float(peaks.max()))
    history = signal.lfilter(np.ones(32) / 32, [1.0], np.r_[0.0, peaks[:-1]])
    rise = 20.0 * np.log10((peaks + 1e-12) / np.maximum(history, floor))
    idx = signal.find_peaks(np.r_[-np.inf, rise, -np.inf], height=5.0, distance=45)[0] - 1
    # Recover the exact peak position inside the winning millisecond.
    loc = np.array([i + np.argmax(np.abs(x[i:i + hop])) // x.shape[1]
                    for i in starts[idx]], dtype=int)
    strength = np.clip((rise[idx] - 4.0) / 9.0, 0.0, 1.0)
    return loc, strength


def _apply_attack_envelope(x, locations, amounts, sr):
    """Apply a linked, raised-cosine gain in dB with 3 ms lead, 14 ms hold and 24 ms release."""
    lead, hold, tail = [round(t * sr / 1000) for t in (3, 14, 24)]
    curve = np.r_[np.sin(np.linspace(0, np.pi / 2, lead, endpoint=False)) ** 2,
                  np.ones(hold), np.cos(np.linspace(0, np.pi / 2, tail)) ** 2]
    # Events are separated by at least 45 ms, so these envelopes never stack.
    for pos, db in zip(locations, amounts):
        a, b = max(0, pos - lead), min(len(x), pos + hold + tail)
        start = a - (pos - lead)
        x[a:b] *= (10.0 ** (db * curve[start:start + b - a] / 20.0))[:, None]


def _individual_wet(x, role, sr, bpm, os_factor, scale):
    if role in ("lead", "backing"):
        intensity = scale if role == "lead" else 0.80 * scale
        return vocal_dance_vocal_chain(x, sr, os_factor, intensity)
    if role == "drums":
        return vocal_dance_drum_chain(x, sr, os_factor, scale)
    if role == "bass":
        return vocal_dance_bass_chain(x, sr, os_factor, scale)
    if role == "synth":
        return vocal_dance_melodic_chain(x, sr, bpm, os_factor, scale)
    if role in ("guitar", "keys", "percussion"):
        drive, wet, protect = {"guitar": (0.38, 0.24, 145), "keys": (0.29, 0.20, 155),
                               "percussion": (0.24, 0.17, 240)}[role]
        return oversampled_class_a_sat(x, sr, drive=1.0 + drive * scale, asym=0.016,
                                       wet=wet * scale, hp_protect_hz=protect,
                                       ms_mode=True, os_factor=os_factor)
    # Ease only unusually strong upper-mid energy in sustained or unclassified parts.
    low, high, depth = {"strings": (4800, 9800, 0.14), "brass": (2200, 5600, 0.18),
                        "other": (6200, 11200, 0.09)}[role]
    band = signal.sosfiltfilt(signal.butter(2, [low, min(high, sr * 0.45)],
                                          btype="bandpass", fs=sr, output="sos"), x, axis=0)
    power = signal.sosfiltfilt(signal.butter(2, 18, fs=sr, output="sos"),
                               np.mean(band * band, axis=1))
    threshold = max(float(np.percentile(power, 80)), float(np.mean(power)), 1e-12)
    reduction = np.clip(1 - threshold / np.maximum(power, threshold), 0, 1)
    return x - (depth * scale * reduction)[:, None] * band


def reamp_individual_stems(orig, sr, stems, bpm, os_factor=8, protect=False):
    """Render every aligned input separately. Bound both each return and their sum."""
    mix_rms = float(np.sqrt(np.mean(orig ** 2)))
    total = np.zeros_like(orig)
    stats = []
    # Sorting materialized items would decode and retain every stem at once.
    for name in sorted(stems):
        dry = stems[name]
        role = individual_stem_role(name)
        share, budget, reference = _STEM_RECIPES[role]
        rms = float(np.sqrt(np.mean(dry ** 2)))
        row = {"stem": name, "role": role, "active": False}
        stats.append(row)
        if rms <= 1e-6 or mix_rms <= 1e-6:
            del dry
            continue
        rel_db = 20 * math.log10(rms / mix_rms)
        scale = float(np.clip(1.0 + 0.025 * (rel_db - reference), 0.78, 1.12))
        delta = _individual_wet(dry, role, sr, bpm, os_factor, scale)
        delta *= rms / max(float(np.sqrt(np.mean(delta ** 2))), 1e-12)
        delta -= dry
        change = float(np.sqrt(np.mean(delta ** 2)))
        amount = min(share, budget * rms / max(change, 1e-12))
        delta *= amount
        row.update(active=True, scale=round(scale, 4), share=round(amount, 4))
        if protect:
            events, strength = _stem_attacks(dry, sr)
            _apply_attack_envelope(delta, events, -15.0 * strength, sr)
            row["attacks"] = len(events)
        row["return_rms_ratio"] = round(float(np.sqrt(np.mean(delta ** 2))) / rms, 6)
        print("  Individual:", json.dumps(row))
        total += delta
        del delta, dry
    total *= min(1.0, 0.06 * mix_rms / max(float(np.sqrt(np.mean(total ** 2))), 1e-12))
    total += orig
    return total, stats


def _preserve_mix_attacks(y, ref, sr, positions, attack_source):
    """Correct small peak changes at mapped drum attacks after the mastering chain."""
    events, strength = _stem_attacks(attack_source, sr)
    mapped = np.searchsorted(positions, events)
    # Normalize level for a fair peak comparison before final loudness matching.
    ratio = np.sqrt(np.mean(y ** 2) / max(np.mean(ref ** 2), 1e-15))
    before, after = round(sr * 0.002), round(sr * 0.018)
    locations, changes = [], []
    for src, dst, weight in zip(events, mapped, strength):
        if src < before or dst < before or src + after >= len(ref) or dst + after >= len(y):
            continue
        if locations and dst - locations[-1] < round(0.042 * sr):
            continue
        target = ratio * np.max(np.abs(ref[src - before:src + after]))
        actual = np.max(np.abs(y[dst - before:dst + after]))
        if min(target, actual) < 0.003:
            continue
        correction = np.clip(0.80 * 20 * np.log10(target / actual), -0.85, 0.85)
        locations.append(dst)
        changes.append(correction * weight)
    _apply_attack_envelope(y, locations, changes, sr)
    print(f"  Transient protection: {len(locations)} mapped mix attacks, maximum ±0.85 dB.")


def reamp_stems_vocal_dance(orig, sr, stems, bpm, os_factor=8):
    """Vocal-dance 4-way Wiener partition + energy-adaptive Balanced-HiFi 8x per-stem chains (Vocals, Drums, Bass, Synth/Melodic)."""
    xv, xd, xb, xm = split_4way_hiphop_wiener(orig, sr, stems)

    if np.std(xv) > 1e-6:
        sv = adaptive_stem_scale(xv, orig, ref_rel_db=-5.5)
        v_proc = vocal_dance_vocal_chain(xv, sr, os_factor=os_factor, scale=sv)
        v_proc *= np.sqrt(np.mean(xv ** 2)) / (np.sqrt(np.mean(v_proc ** 2)) + 1e-12)
    else:
        v_proc = xv

    if np.std(xd) > 1e-6:
        sd = adaptive_stem_scale(xd, orig, ref_rel_db=-4.0)
        d_proc = vocal_dance_drum_chain(xd, sr, os_factor=os_factor, scale=sd)
        d_proc *= np.sqrt(np.mean(xd ** 2)) / (np.sqrt(np.mean(d_proc ** 2)) + 1e-12)
    else:
        d_proc = xd

    if np.std(xb) > 1e-6:
        sb = adaptive_stem_scale(xb, orig, ref_rel_db=-9.0)
        b_proc = vocal_dance_bass_chain(xb, sr, os_factor=os_factor, scale=sb)
        b_proc *= np.sqrt(np.mean(xb ** 2)) / (np.sqrt(np.mean(b_proc ** 2)) + 1e-12)
    else:
        b_proc = xb

    if np.std(xm) > 1e-6:
        sm = adaptive_stem_scale(xm, orig, ref_rel_db=-7.5)
        m_proc = vocal_dance_melodic_chain(xm, sr, bpm, os_factor=os_factor, scale=sm)
        m_proc *= np.sqrt(np.mean(xm ** 2)) / (np.sqrt(np.mean(m_proc ** 2)) + 1e-12)
    else:
        m_proc = xm

    return v_proc + d_proc + b_proc + m_proc


def acoustic_vocal_chain(xv, sr, os_factor=8, scale=1.0):
    """Intimate acoustic/jazz vocal chain: gentle de-ess + ribbon/tube condenser warmth + wooden room."""
    sos_sib = signal.butter(3, [6800.0, min(11500.0, sr * 0.44)], btype="bandpass", fs=sr, output="sos")
    sib = signal.sosfiltfilt(sos_sib, xv, axis=0)
    env = np.sqrt(np.maximum(signal.sosfiltfilt(signal.butter(2, 26.0, btype="lowpass", fs=sr, output="sos"),
                                                np.mean(sib ** 2, axis=1)), 1e-12))
    thr = float(np.percentile(env, 82)) + 1e-6
    att = np.clip((env / thr) ** -0.32, 0.72, 1.0)[:, None]
    y = (xv - sib) + sib * att

    y = peaking_eq(y, sr, 210.0, 1.0, +0.4)
    y = peaking_eq(y, sr, 3800.0, 1.5, -0.6)
    y = oversampled_class_a_sat(y, sr, drive=1.0 + 0.35 * scale, asym=0.045, wet=min(0.32, 0.24 * scale), hp_protect_hz=130.0, ms_mode=False, os_factor=os_factor)
    room_ir = make_diffused_stereo_ir(sr, rt60_s=0.42, predelay_ms=18.0, hp_hz=360.0, lp_hz=8600.0, seed=501)
    y = apply_stereo_ir(y, room_ir, wet=0.055 * scale)
    y = analog_allpass_cascade(y, sr, freqs_L=(3100.0, 6600.0, 11200.0), freqs_R=(3450.0, 7200.0, 12100.0), q=0.66)
    return y


def acoustic_keys_strings_chain(xk, sr, os_factor=8, scale=1.0):
    """Warm ribbon/Neve piano, strings, and orchestral chain with subtle wooden hall stereo depth."""
    y = oversampled_class_a_sat(xk, sr, drive=1.0 + 0.38 * scale, asym=0.040, wet=min(0.34, 0.26 * scale), hp_protect_hz=90.0, ms_mode=True, os_factor=os_factor)
    y = time_domain_bbd_chorus_hq(y, sr, hp_hz=1200.0, base_ms=4.5, depth_ms=0.9, rate_hz=0.22, wet=min(0.06, 0.045 * scale), a_lz=6, lp_cap=14500.0)
    hall_ir = make_diffused_stereo_ir(sr, rt60_s=0.45, predelay_ms=16.0, hp_hz=280.0, lp_hz=9200.0, seed=502)
    y = apply_stereo_ir(y, hall_ir, wet=0.050 * scale)
    return y


def acoustic_guitar_other_chain(xa, sr, os_factor=8, scale=1.0):
    """Natural acoustic guitar / folk / plucked chain (woody body warmth, zero piezo glare, no 4x12 cab)."""
    y = peaking_eq(xa, sr, 160.0, 1.1, +0.7)
    y = peaking_eq(y, sr, 380.0, 1.2, -0.8)
    y = peaking_eq(y, sr, 4200.0, 1.8, -0.9)
    y = oversampled_class_a_sat(y, sr, drive=1.0 + 0.40 * scale, asym=0.042, wet=min(0.32, 0.24 * scale), hp_protect_hz=100.0, ms_mode=True, os_factor=os_factor)
    room_ir = make_diffused_stereo_ir(sr, rt60_s=0.34, predelay_ms=12.0, hp_hz=300.0, lp_hz=9400.0, seed=503)
    y = apply_stereo_ir(y, room_ir, wet=0.045 * scale)
    return y


def acoustic_bass_chain(xb, sr, os_factor=8, scale=1.0):
    """Upright bass / light jazz percussion chain: warm analog body with open natural brushwork."""
    y = signal.sosfiltfilt(signal.butter(3, min(6500.0, sr * 0.38), btype="lowpass", fs=sr, output="sos"), xb, axis=0)
    y = oversampled_class_a_sat(y, sr, drive=1.0 + 0.30 * scale, asym=0.028, wet=min(0.25, 0.18 * scale), hp_protect_hz=85.0, ms_mode=False, os_factor=os_factor)
    return y


def reamp_stems_acoustic(orig, sr, stems, os_factor=8):
    """Acoustic / unplugged / orchestral 4-way Wiener partition + energy-adaptive 8x studio chains."""
    xv, xk, xa, xb = split_4way_acoustic_wiener(orig, sr, stems)

    if np.std(xv) > 1e-6:
        sv = adaptive_stem_scale(xv, orig, ref_rel_db=-6.0)
        v_proc = acoustic_vocal_chain(xv, sr, os_factor=os_factor, scale=sv)
        v_proc *= np.sqrt(np.mean(xv ** 2)) / (np.sqrt(np.mean(v_proc ** 2)) + 1e-12)
    else:
        v_proc = xv

    if np.std(xk) > 1e-6:
        sk = adaptive_stem_scale(xk, orig, ref_rel_db=-5.0)
        k_proc = acoustic_keys_strings_chain(xk, sr, os_factor=os_factor, scale=sk)
        k_proc *= np.sqrt(np.mean(xk ** 2)) / (np.sqrt(np.mean(k_proc ** 2)) + 1e-12)
    else:
        k_proc = xk

    if np.std(xa) > 1e-6:
        sa = adaptive_stem_scale(xa, orig, ref_rel_db=-6.5)
        a_proc = acoustic_guitar_other_chain(xa, sr, os_factor=os_factor, scale=sa)
        a_proc *= np.sqrt(np.mean(xa ** 2)) / (np.sqrt(np.mean(a_proc ** 2)) + 1e-12)
    else:
        a_proc = xa

    if np.std(xb) > 1e-6:
        sb = adaptive_stem_scale(xb, orig, ref_rel_db=-10.0)
        b_proc = acoustic_bass_chain(xb, sr, os_factor=os_factor, scale=sb)
        b_proc *= np.sqrt(np.mean(xb ** 2)) / (np.sqrt(np.mean(b_proc ** 2)) + 1e-12)
    else:
        b_proc = xb

    return v_proc + k_proc + a_proc + b_proc


def detect_hf_cliff_hz(x_full, sr):
    M = 0.5 * (x_full[:, 0] + x_full[:, 1])
    fq, P = signal.welch(M, sr, nperseg=8192)
    Pd = 10.0 * np.log10(P + 1e-20)
    nyq = sr / 2.0
    best_hz, best_drop = min(18000.0, nyq - 2500.0), 0.0
    for fc in np.arange(14500.0, nyq - 2200.0, 250.0):
        e_lo = float(np.mean(Pd[(fq >= fc - 1500.0) & (fq < fc)]))
        e_hi = float(np.mean(Pd[(fq >= fc + 500.0) & (fq < min(fc + 2500.0, nyq - 200.0))]))
        if e_lo - e_hi > best_drop:
            best_drop = e_lo - e_hi
            best_hz = float(fc)
    return best_hz, best_drop


def build_linear_phase_comb_fir(x_full, sr, max_cut_db=2.4, fir_taps=4097):
    """Build an exact 0.000-degree Linear-Phase Blackman-windowed FIR for conservative comb flattening."""
    n_fft, hop = 16384, 4096
    win = signal.windows.hann(n_fft, sym=False)
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    hi_cap = min(18200.0, sr * 0.42)
    h_kernels = []

    for ch in range(2):
        _, _, Z = signal.stft(x_full[:, ch], sr, window=win, nperseg=n_fft, noverlap=n_fft - hop)
        mag_db = 20.0 * np.log10(np.abs(Z) + 1e-9)
        mean_db = np.mean(mag_db, axis=1)
        floor_db = np.percentile(mag_db, 25, axis=1)
        exc_m = mean_db - signal.medfilt(mean_db, kernel_size=61)
        exc_f = floor_db - signal.medfilt(floor_db, kernel_size=61)

        band = (freqs >= 2200.0) & (freqs <= hi_cap)
        stat_exc = np.zeros_like(freqs)
        stat_exc[band] = np.maximum(0.0, np.minimum(exc_m[band], exc_f[band]))
        cut_db = np.where(stat_exc > 0.50, np.clip(stat_exc, 0.0, max_cut_db), 0.0)
        cut_db = np.convolve(cut_db, [0.25, 0.5, 0.25], mode="same")
        g_raw = 10.0 ** (-cut_db / 20.0)

        k_sm = 401
        avg_loss_db = np.convolve(cut_db, np.ones(k_sm) / k_sm, mode="same")
        g_bal = g_raw * (10.0 ** (np.clip(avg_loss_db, 0.0, 0.72) / 20.0))

        if ch == 0:
            print(f"  [Comb-FIR] Linear-phase FIR ({fir_taps} taps): {int(np.sum(cut_db > 0.2))} narrow comb bins (max -{cut_db.max():.2f} dB, broadband restore max +{avg_loss_db.max():.2f} dB)")

        h_full = np.fft.irfft(g_bal, n=n_fft)
        h_shift = np.fft.fftshift(h_full)
        mid = n_fft // 2
        half = fir_taps // 2
        h_fir = h_shift[mid - half:mid + half + 1] * signal.windows.blackman(fir_taps)
        h_kernels.append(h_fir)

    return h_kernels


def apply_linear_phase_fir(x, h_kernels):
    y = np.empty_like(x)
    for ch in range(2):
        y[:, ch] = signal.fftconvolve(x[:, ch], h_kernels[ch], mode="same")
    return y


def linear_phase_elec_mastering_contour(y, x_ref, sr, fir_taps=2049):
    """
    Linear-phase mastering console contour for electronic tracks:
    Anchors 30 Hz - 15 kHz to reference + subtle mastering polish (+0.45 dB @ 55 Hz tight sub,
    -0.55 dB @ 240 Hz low-mid de-mud, +0.30 dB @ 9.5 kHz open air).
    """
    n_fft = 8192
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    log_f = np.log2(np.maximum(freqs, 20.0))
    anchors = np.array([55.0, 120.0, 240.0, 600.0, 1600.0, 4200.0, 9500.0, 14500.0])
    polish_db = np.array([+0.45, 0.0, -0.55, -0.15, 0.0, +0.10, +0.30, +0.20])
    f_w, Pr = signal.welch(0.5 * (x_ref[:, 0] + x_ref[:, 1]), sr, nperseg=4096)
    _, Pp = signal.welch(0.5 * (y[:, 0] + y[:, 1]), sr, nperseg=4096)
    d_anc = np.zeros(len(anchors), dtype=np.float64)
    for i, fc in enumerate(anchors):
        m = (f_w >= fc * 0.72) & (f_w <= fc * 1.38)
        if np.any(m):
            raw = 10.0 * np.log10((np.sum(Pr[m]) + 1e-20) / (np.sum(Pp[m]) + 1e-20))
            d_anc[i] = float(np.clip(raw + polish_db[i], -1.2, 1.2))
    w = np.exp(-0.5 * ((log_f[:, None] - np.log2(anchors)[None, :]) / 0.68) ** 2)
    w /= (np.sum(w, axis=1, keepdims=True) + 1e-8)
    fade = np.clip((freqs - 35.0) / 25.0, 0.0, 1.0) * np.clip((18500.0 - freqs) / 3000.0, 0.0, 1.0)
    H = 10.0 ** (((w @ d_anc) * fade) / 20.0)
    h_full = np.fft.fftshift(np.fft.irfft(H, n=n_fft))
    mid, half = n_fft // 2, fir_taps // 2
    h_fir = h_full[mid - half:mid + half + 1] * signal.windows.blackman(fir_taps)
    out = np.empty_like(y)
    for ch in range(2):
        out[:, ch] = signal.fftconvolve(y[:, ch], h_fir, mode="same")
    return out


def elec_air_regenerate(x, sr, xover_hz=15200.0, air_mix=0.78, os_factor=8):
    """Oversampled (default 8x / 384 kHz) silky electronic air above 15.2 kHz (keeps 4-15 kHz open)."""
    nyq = sr / 2.0
    if nyq < xover_hz + 2500.0:
        return x
    N = len(x)
    x_lo = signal.sosfiltfilt(signal.butter(4, xover_hz, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    x_base = 0.45 * x_lo + 0.55 * x

    src = signal.sosfiltfilt(signal.butter(4, [7200.0, min(14800.0, xover_hz - 400.0)], btype="bandpass", fs=sr, output="sos"), x_lo, axis=0)
    harm = np.empty_like(x)
    blk, pad = 262144, 1024
    for s0 in range(0, N, blk):
        s1 = min(N, s0 + blk)
        a, b = max(0, s0 - pad), min(N, s1 + pad)
        seg = src[a:b]
        rms = max(float(np.sqrt(np.mean(seg ** 2))), 1e-6)
        o0 = s0 - a
        for ch in range(2):
            u = signal.resample_poly(seg[:, ch] / rms, os_factor, 1)
            exc = (np.sqrt(u * u + 0.06) - math.sqrt(0.06)) + 0.16 * np.tanh(2.0 * u)
            dn = signal.resample_poly(exc, 1, os_factor)[:len(seg)] * rms
            harm[s0:s1, ch] = dn[o0:o0 + (s1 - s0)]

    out_lp = min(22400.0, nyq - 1200.0)
    harm = signal.sosfiltfilt(signal.butter(4, [xover_hz, out_lp], btype="bandpass", fs=sr, output="sos"), harm, axis=0)
    env_sq = signal.sosfiltfilt(signal.butter(2, 26.0, btype="lowpass", fs=sr, output="sos"), np.mean(src ** 2, axis=1))
    env = np.sqrt(np.maximum(env_sq, 0.0))
    ref_e = float(np.percentile(env, 75)) + 1e-9
    gate = np.clip(env / (ref_e * 0.15), 0.0, 1.0)[:, None]

    orig_hi = signal.sosfiltfilt(signal.butter(4, [xover_hz, min(19200.0, nyq - 1500.0)], btype="bandpass", fs=sr, output="sos"), x, axis=0)
    orig_hi_rms = float(np.sqrt(np.mean(orig_hi ** 2))) + 1e-9
    harm_g = harm * gate
    harm_rms = float(np.sqrt(np.mean(harm_g ** 2))) + 1e-9
    return x_base + harm_g * (orig_hi_rms / harm_rms) * air_mix


def rock_tape_hf_regenerate(x, sr, xover_hz=10500.0, air_mix=0.84, os_factor=8):
    """15-ips tape rolloff at 10.5 kHz + 8x-oversampled envelope-gated analog HF harmonic regeneration."""
    nyq = sr / 2.0
    if nyq < xover_hz + 3500.0:
        return x
    N = len(x)
    x_tape = signal.sosfiltfilt(signal.butter(4, xover_hz, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    x_base = 0.90 * x_tape + 0.10 * x

    src = signal.sosfiltfilt(signal.butter(4, [4600.0, xover_hz - 200.0], btype="bandpass", fs=sr, output="sos"), x_tape, axis=0)
    harm = np.empty_like(x)
    blk, pad = 262144, 1024
    for s0 in range(0, N, blk):
        s1 = min(N, s0 + blk)
        a, b = max(0, s0 - pad), min(N, s1 + pad)
        seg = src[a:b]
        rms = max(float(np.sqrt(np.mean(seg ** 2))), 1e-6)
        o0 = s0 - a
        for ch in range(2):
            u = signal.resample_poly(seg[:, ch] / rms, os_factor, 1)
            exc = (np.sqrt(u * u + 0.10) - math.sqrt(0.10)) + 0.18 * np.tanh(1.7 * u)
            dn = signal.resample_poly(exc, 1, os_factor)[:len(seg)] * rms
            harm[s0:s1, ch] = dn[o0:o0 + (s1 - s0)]

    harm = signal.sosfiltfilt(signal.butter(4, xover_hz, btype="highpass", fs=sr, output="sos"), harm, axis=0)
    harm = signal.sosfiltfilt(signal.butter(2, min(16500.0, nyq - 2500.0), btype="lowpass", fs=sr, output="sos"), harm, axis=0)
    harm = signal.sosfiltfilt(signal.butter(3, xover_hz, btype="highpass", fs=sr, output="sos"), harm, axis=0)

    env_sq = signal.sosfiltfilt(signal.butter(2, 30.0, btype="lowpass", fs=sr, output="sos"), np.mean(src ** 2, axis=1))
    env = np.sqrt(np.maximum(env_sq, 0.0))
    ref_e = float(np.percentile(env, 75)) + 1e-9
    gate = np.clip(env / (ref_e * 0.16), 0.0, 1.0)[:, None]

    orig_hi = signal.sosfiltfilt(signal.butter(4, [xover_hz, min(18500.0, nyq - 1500.0)], btype="bandpass", fs=sr, output="sos"), x, axis=0)
    orig_hi_rms = float(np.sqrt(np.mean(orig_hi ** 2))) + 1e-9
    harm_g = harm * gate
    harm_rms = float(np.sqrt(np.mean(harm_g ** 2))) + 1e-9
    return x_base + harm_g * (orig_hi_rms / harm_rms) * air_mix


def multiband_analog_glue(x, sr):
    """Gentle 3-band analog mastering bus glue (1.8:1, <=1.8 dB GR per band)."""
    b_lo = signal.sosfiltfilt(signal.butter(4, 210.0, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    b_hi = signal.sosfiltfilt(signal.butter(4, 3400.0, btype="highpass", fs=sr, output="sos"), x, axis=0)
    b_mid = x - b_lo - b_hi

    def comp_band(sig, lp_hz, ratio, max_gr_db, pct):
        m = 0.5 * (sig[:, 0] + sig[:, 1])
        env = np.sqrt(np.maximum(signal.sosfilt(signal.butter(2, lp_hz, btype="lowpass", fs=sr, output="sos"), m ** 2), 1e-12))
        thr = float(np.percentile(env, pct)) + 1e-6
        g = np.clip(np.maximum(env / thr, 1.0) ** (1.0 / ratio - 1.0), 10.0 ** (-max_gr_db / 20.0), 1.0)
        g = signal.sosfilt(signal.butter(2, lp_hz * 1.5, btype="lowpass", fs=sr, output="sos"), g)
        return sig * g[:, None]

    return comp_band(b_lo, 5.0, 1.7, 1.4, 70) + comp_band(b_mid, 9.0, 1.8, 1.6, 68) + comp_band(b_hi, 14.0, 1.9, 1.8, 72)


def analog_allpass_cascade(x, sr, freqs_L=(5400.0, 9100.0, 13600.0), freqs_R=(5850.0, 9800.0, 14500.0), q=0.72):
    y = x.copy()
    nyq = sr / 2.0
    for ch, flist in [(0, freqs_L), (1, freqs_R)]:
        sig = y[:, ch]
        for fc in flist:
            if fc >= nyq * 0.88:
                continue
            w0 = 2.0 * math.pi * fc / sr
            alpha = math.sin(w0) / (2.0 * q)
            cw = math.cos(w0)
            a0 = 1.0 + alpha
            b = np.array([1.0 - alpha, -2.0 * cw, 1.0 + alpha]) / a0
            a = np.array([1.0, -2.0 * cw / a0, (1.0 - alpha) / a0])
            sig = signal.lfilter(b, a, sig)
        y[:, ch] = sig
    return y


def time_domain_slow_mastering_breath(x, sr, max_db=0.40, seed=2026):
    rng = np.random.default_rng(seed)
    N = len(x)
    t = np.arange(N, dtype=np.float64) / sr
    y = x.copy()
    for fc in [300.0, 900.0, 2400.0, 5800.0]:
        sos_bp = signal.butter(2, [fc * 0.65, fc * 1.55], btype="bandpass", fs=sr, output="sos")
        band_sig = signal.sosfiltfilt(sos_bp, y, axis=0)
        gain_db = max_db * np.sin(2.0 * np.pi * rng.uniform(0.04, 0.11) * t + rng.uniform(0, 2 * np.pi))
        y += band_sig * ((10.0 ** (gain_db / 20.0) - 1.0)[:, None])
    return y


def stereo_linked_lanczos8_timing_breath(x, sr, max_rate=0.0012, varispeed_pct=0.0, phrase_pct=0.0, bar_pct=0.0, seed=2026, *, return_positions=False):
    """Stereo-linked Lanczos-8 timing breath + optional analog tape varispeed & drummer phrase/bar pocket."""
    rng = np.random.default_rng(seed)
    N_in = len(x)
    base_rate = 1.0 + (varispeed_pct / 100.0)
    N_out = N_in if abs(varispeed_pct) < 1e-6 else int(round(N_in / base_rate))
    dur = N_out / sr

    if phrase_pct > 0.0 or bar_pct > 0.0:
        n_ph = max(8, int(round(dur / 10.0)) + 2)
        ph = rng.uniform(-phrase_pct / 100.0, phrase_pct / 100.0, size=n_ph)
        ph -= np.mean(ph)
        r_ph = np.interp(np.arange(N_out, dtype=np.float64), np.linspace(0, N_out - 1, n_ph), ph)
        k1 = min(int(sr * 3.0), max(3, N_out // 4))
        r_ph = signal.convolve(r_ph, np.ones(k1) / k1, mode="same")

        n_br = max(24, int(round(dur / 0.85)) + 2)
        br = rng.uniform(-bar_pct / 100.0, bar_pct / 100.0, size=n_br)
        br -= np.mean(br)
        r_br = np.interp(np.arange(N_out, dtype=np.float64), np.linspace(0, N_out - 1, n_br), br)
        k2 = min(int(sr * 0.35), max(3, N_out // 8))
        r_br = signal.convolve(r_br, np.ones(k2) / k2, mode="same")
        rate_t = r_ph + r_br
    else:
        n_knots = max(12, int(round(dur * 0.22)) + 2)
        kr = rng.uniform(-max_rate, max_rate, size=n_knots)
        kr -= np.mean(kr)
        rate_t = np.interp(np.arange(N_out, dtype=np.float64), np.linspace(0, N_out - 1, n_knots), kr)
        k_ma = min(int(sr * 1.2), max(3, N_out // 4))
        rate_t = signal.convolve(rate_t, np.ones(k_ma) / k_ma, mode="same")

    rate_t -= np.mean(rate_t)
    rp = np.clip(np.cumsum(base_rate + rate_t) - base_rate, 0.0, N_in - 1.001)
    y_L = lanczos_resample_variable(x[:, 0], rp, a_lz=8)
    y_R = lanczos_resample_variable(x[:, 1], rp, a_lz=8)
    result = np.stack([y_L, y_R], axis=1)
    return (result, rp) if return_positions else result


def apply_full_mix_cleanup_electronic(x, x_ref, sr, comb_firs, varispeed_pct=0.0, os_factor=8, seed=2026):
    y = apply_linear_phase_fir(x, comb_firs)
    y = elec_air_regenerate(y, sr, xover_hz=15200.0, air_mix=0.78, os_factor=os_factor)
    y = analog_allpass_cascade(y, sr, freqs_L=(5400.0, 9100.0, 13600.0), freqs_R=(5850.0, 9800.0, 14500.0), q=0.72)
    y = time_domain_slow_mastering_breath(y, sr, max_db=0.40, seed=seed)
    y = stereo_linked_lanczos8_timing_breath(y, sr, max_rate=0.0012, varispeed_pct=varispeed_pct, seed=seed)
    y = elliptical_sub_mono_and_ms_bloom(y, sr, sub_hz=95.0, side_lift_db=0.75, bloom_hp_hz=350.0)
    y = oversampled_class_a_sat(y, sr, drive=1.22, asym=0.015, wet=0.11, hp_protect_hz=120.0, ms_mode=True, os_factor=os_factor)
    y = linear_phase_elec_mastering_contour(y, x_ref, sr, fir_taps=2049)
    y = np.stack([0.988 * y[:, 0] + 0.012 * y[:, 1], 0.988 * y[:, 1] + 0.012 * y[:, 0]], axis=1)
    rng = np.random.default_rng(seed + 3540)
    N = len(y)
    for ch in range(2):
        w = rng.standard_normal(N)
        b_lp, a_lp = signal.butter(1, 3500.0, btype="lowpass", fs=sr)
        pink = signal.lfilter(b_lp, a_lp, w)
        pink *= (10.0 ** (-82.0 / 20.0)) / (np.sqrt(np.mean(pink ** 2)) + 1e-12)
        y[:, ch] += pink
    return y


def apply_full_mix_cleanup_rock(x, sr, comb_firs, varispeed_pct=1.15, os_factor=8, no_limiter=False, seed=2026):
    y = apply_linear_phase_fir(x, comb_firs)
    y = rock_tape_hf_regenerate(y, sr, xover_hz=10500.0, air_mix=0.84, os_factor=os_factor)
    y = analog_allpass_cascade(y, sr, freqs_L=(3200.0, 5500.0, 8400.0, 11900.0, 15500.0),
                               freqs_R=(3550.0, 6050.0, 9150.0, 12700.0, 16400.0), q=0.72)
    y = time_domain_slow_mastering_breath(y, sr, max_db=0.45, seed=seed)
    live_ir = make_diffused_stereo_ir(sr, rt60_s=0.18, predelay_ms=6.0, hp_hz=260.0, lp_hz=10500.0, seed=303)
    y = apply_stereo_ir(y, live_ir, wet=0.042)
    if not no_limiter:
        y = multiband_analog_glue(y, sr)
    y = peaking_eq(y, sr, 180.0, 1.0, -1.1)
    y = stereo_linked_lanczos8_timing_breath(y, sr, varispeed_pct=varispeed_pct, phrase_pct=0.80, bar_pct=0.45, seed=seed + 5145)
    y = elliptical_sub_mono_and_ms_bloom(y, sr, sub_hz=105.0, side_lift_db=0.70, bloom_hp_hz=300.0)
    y = oversampled_class_a_sat(y, sr, drive=1.28, asym=0.020, wet=0.14, hp_protect_hz=120.0, ms_mode=True, os_factor=os_factor)
    y = np.stack([0.98 * y[:, 0] + 0.02 * y[:, 1], 0.98 * y[:, 1] + 0.02 * y[:, 0]], axis=1)
    rng = np.random.default_rng(seed + 5650)
    N = len(y)
    for ch in range(2):
        w = rng.standard_normal(N)
        b_lp, a_lp = signal.butter(1, 3500.0, btype="lowpass", fs=sr)
        pink = signal.lfilter(b_lp, a_lp, w)
        pink *= (10.0 ** (-80.0 / 20.0)) / (np.sqrt(np.mean(pink ** 2)) + 1e-12)
        y[:, ch] += pink
    return y


def hiphop_analog_hf_regenerate(x, sr, xover_hz=10800.0, air_mix=1.22, os_factor=8):
    """8x-oversampled hip-hop HF regeneration above 10.8 kHz with smooth open air up to 21.5 kHz."""
    nyq = sr / 2.0
    if nyq < xover_hz + 3500.0:
        return x
    N = len(x)
    x_tape = signal.sosfiltfilt(signal.butter(4, xover_hz, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    x_base = 0.86 * x_tape + 0.14 * x

    src = signal.sosfiltfilt(signal.butter(4, [4800.0, xover_hz - 200.0], btype="bandpass", fs=sr, output="sos"), x_tape, axis=0)
    harm = np.empty_like(x)
    blk, pad = 262144, 1024
    for s0 in range(0, N, blk):
        s1 = min(N, s0 + blk)
        a, b = max(0, s0 - pad), min(N, s1 + pad)
        seg = src[a:b]
        rms = max(float(np.sqrt(np.mean(seg ** 2))), 1e-6)
        o0 = s0 - a
        for ch in range(2):
            u = signal.resample_poly(seg[:, ch] / rms, os_factor, 1)
            exc = (np.sqrt(u * u + 0.14) - math.sqrt(0.14)) + 0.22 * np.tanh(1.6 * u)
            dn = signal.resample_poly(exc, 1, os_factor)[:len(seg)] * rms
            harm[s0:s1, ch] = dn[o0:o0 + (s1 - s0)]

    out_lp = min(21500.0, nyq - 1500.0)
    harm = signal.sosfiltfilt(signal.butter(4, [xover_hz, out_lp], btype="bandpass", fs=sr, output="sos"), harm, axis=0)
    harm_hi = signal.sosfiltfilt(signal.butter(2, min(16000.0, nyq - 4000.0), btype="lowpass", fs=sr, output="sos"), harm, axis=0)
    harm = 0.72 * harm_hi + 0.28 * harm

    env_sq = signal.sosfiltfilt(signal.butter(2, 26.0, btype="lowpass", fs=sr, output="sos"), np.mean(src ** 2, axis=1))
    env = np.sqrt(np.maximum(env_sq, 0.0))
    ref_e = float(np.percentile(env, 75)) + 1e-9
    gate = np.clip(env / (ref_e * 0.14), 0.0, 1.0)[:, None]

    orig_hi = signal.sosfiltfilt(signal.butter(4, [xover_hz, min(18500.0, nyq - 1500.0)], btype="bandpass", fs=sr, output="sos"), x, axis=0)
    orig_hi_rms = float(np.sqrt(np.mean(orig_hi ** 2))) + 1e-9
    harm_g = harm * gate
    harm_rms = float(np.sqrt(np.mean(harm_g ** 2))) + 1e-9
    return x_base + harm_g * (orig_hi_rms / harm_rms) * air_mix


def hiphop_multiband_glue(x, sr):
    """Punchy hip-hop 3-band analog bus glue (light sub GR <=1.0 dB so kick & 808 stay huge)."""
    b_lo = signal.sosfiltfilt(signal.butter(4, 180.0, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    b_hi = signal.sosfiltfilt(signal.butter(4, 3400.0, btype="highpass", fs=sr, output="sos"), x, axis=0)
    b_mid = x - b_lo - b_hi

    def comp_band(sig, lp_hz, ratio, max_gr_db, pct):
        m = 0.5 * (sig[:, 0] + sig[:, 1])
        env = np.sqrt(np.maximum(signal.sosfilt(signal.butter(2, lp_hz, btype="lowpass", fs=sr, output="sos"), m ** 2), 1e-12))
        thr = float(np.percentile(env, pct)) + 1e-6
        g = np.clip(np.maximum(env / thr, 1.0) ** (1.0 / ratio - 1.0), 10.0 ** (-max_gr_db / 20.0), 1.0)
        g = signal.sosfilt(signal.butter(2, lp_hz * 1.6, btype="lowpass", fs=sr, output="sos"), g)
        return sig * g[:, None]

    return comp_band(b_lo, 6.0, 1.45, 1.0, 74) + comp_band(b_mid, 9.5, 1.75, 1.5, 68) + comp_band(b_hi, 14.0, 1.80, 1.6, 72)


def transparent_oversampled_ceiling(x, sr, ceiling_db=-1.6, knee_db=2.2, os_factor=8):
    """Oversampled transparent soft-knee true-peak safety ceiling (only shaves rare >ceiling transient spikes)."""
    ceil_lin = 10.0 ** (ceiling_db / 20.0)
    knee_lin = ceil_lin * (10.0 ** (-knee_db / 20.0))
    span = ceil_lin - knee_lin
    N = len(x)
    out = np.empty_like(x)
    blk, pad = 262144, 1024
    for s0 in range(0, N, blk):
        s1 = min(N, s0 + blk)
        a, b = max(0, s0 - pad), min(N, s1 + pad)
        seg = x[a:b]
        o0 = s0 - a
        for ch in range(2):
            u = signal.resample_poly(seg[:, ch], os_factor, 1)
            au = np.abs(u)
            over = np.maximum(au - knee_lin, 0.0)
            shaped = np.where(au > knee_lin, np.sign(u) * (knee_lin + span * np.tanh(over / span)), u)
            dn = signal.resample_poly(shaped, 1, os_factor)[:len(seg)]
            out[s0:s1, ch] = dn[o0:o0 + (s1 - s0)]
    return out


def _match_and_protect_peaks(audio, sr, target_lufs, meter_path, *, os_factor,
                             no_limiter, force_python, rematch):
    """Match gain and protect processed audio in both audition and full modes."""
    def meter(samples):
        # Keep peaks above full scale intact until gain and limiting are settled.
        sf.write(meter_path, samples, sr, subtype="FLOAT")
        return measure_lufs_lra_tp(meter_path, force_python=force_python)

    loudness, _, measured_tp = meter(audio)
    gain_db = target_lufs - loudness
    audio *= 10.0 ** (gain_db / 20.0)
    if no_limiter:
        # Preserve the existing gain-only sample headroom in bypass mode.
        peak = float(np.max(np.abs(audio)))
        limit = 10.0 ** (-0.5 / 20.0)
        if peak > limit:
            audio *= limit / peak
        return audio

    # Account for both the selected meter and the unrounded oversampled waveform.
    if measured_tp + gain_db < -1.2 and _true_peak_db(audio, os_factor) < -1.2:
        return audio
    audio = transparent_oversampled_ceiling(audio, sr, ceiling_db=-1.6, knee_db=2.2, os_factor=os_factor)
    loudness, _, measured_tp = meter(audio)
    if rematch and abs(target_lufs - loudness) > 0.05:
        audio *= 10.0 ** ((target_lufs - loudness) / 20.0)
        audio = transparent_oversampled_ceiling(audio, sr, ceiling_db=-1.6, knee_db=2.0, os_factor=os_factor)
        _, _, measured_tp = meter(audio)
    # Resampling back down can introduce new peaks. Leave room for meter rounding and dither.
    peak_db = max(measured_tp, _true_peak_db(audio, os_factor))
    if peak_db > -1.05:
        audio *= 10.0 ** ((-1.05 - peak_db) / 20.0)
    return audio


def apply_full_mix_cleanup_hiphop(x, sr, comb_firs, varispeed_pct=1.10, os_factor=8, no_limiter=False, seed=2026):
    y = apply_linear_phase_fir(x, comb_firs)
    y = hiphop_analog_hf_regenerate(y, sr, xover_hz=10800.0, air_mix=1.22, os_factor=os_factor)
    y = analog_allpass_cascade(y, sr, freqs_L=(3200.0, 5500.0, 8400.0, 11900.0, 15500.0),
                               freqs_R=(3550.0, 6050.0, 9150.0, 12700.0, 16400.0), q=0.72)
    y = time_domain_slow_mastering_breath(y, sr, max_db=0.45, seed=seed)
    room_ir = make_diffused_stereo_ir(sr, rt60_s=0.12, predelay_ms=5.0, hp_hz=320.0, lp_hz=10200.0, seed=403)
    y = apply_stereo_ir(y, room_ir, wet=0.024)
    if not no_limiter:
        y = hiphop_multiband_glue(y, sr)
    y = peaking_eq(y, sr, 58.0, 0.85, +1.0)
    y = peaking_eq(y, sr, 190.0, 1.0, -1.0)
    y = peaking_eq(y, sr, 6800.0, 0.75, +1.4)
    y = peaking_eq(y, sr, 12500.0, 0.80, +1.0)
    y = stereo_linked_lanczos8_timing_breath(
        y, sr, varispeed_pct=varispeed_pct, phrase_pct=0.55, bar_pct=0.35, seed=seed + 6145
    )
    y = elliptical_sub_mono_and_ms_bloom(y, sr, sub_hz=95.0, side_lift_db=0.75, bloom_hp_hz=320.0)
    y = oversampled_class_a_sat(y, sr, drive=1.26, asym=0.020, wet=0.14, hp_protect_hz=115.0, ms_mode=True, os_factor=os_factor)
    y = np.stack([0.982 * y[:, 0] + 0.018 * y[:, 1], 0.982 * y[:, 1] + 0.018 * y[:, 0]], axis=1)
    rng = np.random.default_rng(seed + 6650)
    N = len(y)
    for ch in range(2):
        w = rng.standard_normal(N)
        b_lp, a_lp = signal.butter(1, 3500.0, btype="lowpass", fs=sr)
        pink = signal.lfilter(b_lp, a_lp, w)
        pink *= (10.0 ** (-80.0 / 20.0)) / (np.sqrt(np.mean(pink ** 2)) + 1e-12)
        y[:, ch] += pink
    return y


def vocal_dance_hf_regenerate(x, sr, xover_hz=11200.0, replace_frac=0.82, air_mix=1.06, os_factor=8):
    """8x-oversampled vocal-dance HF regeneration above 11.2 kHz (82% replace, silky open air up to 22.6 kHz)."""
    nyq = sr / 2.0
    if nyq < xover_hz + 3000.0:
        return x
    N = len(x)
    x_tape = signal.sosfiltfilt(signal.butter(4, xover_hz, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    x_base = replace_frac * x_tape + (1.0 - replace_frac) * x

    src = signal.sosfiltfilt(signal.butter(4, [5200.0, xover_hz - 250.0], btype="bandpass", fs=sr, output="sos"), x_tape, axis=0)
    harm = np.empty_like(x)
    blk, pad = 262144, 1024
    for s0 in range(0, N, blk):
        s1 = min(N, s0 + blk)
        a, b = max(0, s0 - pad), min(N, s1 + pad)
        seg = src[a:b]
        rms = max(float(np.sqrt(np.mean(seg ** 2))), 1e-6)
        o0 = s0 - a
        for ch in range(2):
            u = signal.resample_poly(seg[:, ch] / rms, os_factor, 1)
            exc = (np.sqrt(u * u + 0.09) - math.sqrt(0.09)) + 0.20 * np.tanh(1.9 * u)
            dn = signal.resample_poly(exc, 1, os_factor)[:len(seg)] * rms
            harm[s0:s1, ch] = dn[o0:o0 + (s1 - s0)]

    out_lp = min(22600.0, nyq - 1100.0)
    harm = signal.sosfiltfilt(signal.butter(4, [xover_hz, out_lp], btype="bandpass", fs=sr, output="sos"), harm, axis=0)
    harm_warm = signal.sosfiltfilt(signal.butter(1, min(18200.0, nyq - 3000.0), btype="lowpass", fs=sr, output="sos"), harm, axis=0)
    harm = 0.45 * harm_warm + 0.55 * harm

    env_sq = signal.sosfiltfilt(signal.butter(2, 28.0, btype="lowpass", fs=sr, output="sos"), np.mean(src ** 2, axis=1))
    env = np.sqrt(np.maximum(env_sq, 0.0))
    ref_e = float(np.percentile(env, 75)) + 1e-9
    gate = np.clip(env / (ref_e * 0.14), 0.0, 1.0)[:, None]

    orig_hi = signal.sosfiltfilt(signal.butter(4, [xover_hz, min(18500.0, nyq - 1500.0)], btype="bandpass", fs=sr, output="sos"), x, axis=0)
    orig_hi_rms = float(np.sqrt(np.mean(orig_hi ** 2))) + 1e-9
    harm_g = harm * gate
    harm_rms = float(np.sqrt(np.mean(harm_g ** 2))) + 1e-9
    return x_base + harm_g * (orig_hi_rms / harm_rms) * air_mix


def vocal_dance_multiband_glue(x, sr):
    """True dual-mono mastering-grade 3-band bus glue (independent L/R envelopes, <=0.95 dB GR, zero pumping)."""
    b_lo = signal.sosfiltfilt(signal.butter(4, 185.0, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    b_hi = signal.sosfiltfilt(signal.butter(4, 3400.0, btype="highpass", fs=sr, output="sos"), x, axis=0)
    b_mid = x - b_lo - b_hi

    def comp_band_dm(sig, lp_hz, ratio, max_gr_db, pct, ch_offset=0.0):
        out = np.empty_like(sig)
        for ch in range(2):
            s = sig[:, ch]
            lp = lp_hz * (1.0 + (ch_offset if ch == 0 else -ch_offset))
            env = np.sqrt(np.maximum(signal.sosfilt(signal.butter(2, lp, btype="lowpass", fs=sr, output="sos"), s ** 2), 1e-12))
            thr = float(np.percentile(env, pct)) + 1e-6
            g = np.clip(np.maximum(env / thr, 1.0) ** (1.0 / ratio - 1.0), 10.0 ** (-max_gr_db / 20.0), 1.0)
            g = signal.sosfilt(signal.butter(2, lp * 1.6, btype="lowpass", fs=sr, output="sos"), g)
            out[:, ch] = s * g
        return out

    return (
        comp_band_dm(b_lo, 5.5, 1.25, 0.55, 76, 0.06)
        + comp_band_dm(b_mid, 8.5, 1.48, 0.95, 68, 0.08)
        + comp_band_dm(b_hi, 12.0, 1.48, 0.95, 72, 0.08)
    )


def dual_mono_console_eq_tolerance(x, sr):
    """Authentic analog mastering console L/R component tolerances (+/-0.40 dB broad Q=0.65 curves, zero comb/fuzz)."""
    L = x[:, 0:1].copy()
    R = x[:, 1:2].copy()
    L = peaking_eq(L, sr, 420.0, 0.65, -0.32)
    L = peaking_eq(L, sr, 1550.0, 0.65, +0.38)
    L = peaking_eq(L, sr, 5800.0, 0.65, -0.36)
    L = peaking_eq(L, sr, 11800.0, 0.65, +0.42)

    R = peaking_eq(R, sr, 420.0, 0.65, +0.32)
    R = peaking_eq(R, sr, 1550.0, 0.65, -0.38)
    R = peaking_eq(R, sr, 5800.0, 0.65, +0.36)
    R = peaking_eq(R, sr, 11800.0, 0.65, -0.42)
    return np.hstack([L, R])


def dual_mono_class_a_sheen(x, sr, os_factor=8):
    """Dual-mono 8x Class-A output transformers (complementary subtle L/R bias, sub-125 Hz protected, zero fuzz)."""
    x_lo = signal.sosfiltfilt(signal.butter(4, 125.0, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    x_hi = x - x_lo
    out_hi = np.empty_like(x_hi)
    params = [(1.24, +0.022, 0.14), (1.29, -0.022, 0.14)]
    blk, pad = 262144, 1024
    N = len(x_hi)
    for ch, (drive, asym, wet) in enumerate(params):
        rms = max(float(np.sqrt(np.mean(x_hi[:, ch] ** 2))), 1e-6)
        sat_ch = np.empty(N, dtype=np.float64)
        for s0 in range(0, N, blk):
            s1 = min(N, s0 + blk)
            a, b = max(0, s0 - pad), min(N, s1 + pad)
            seg = x_hi[a:b, ch] / rms
            u = signal.resample_poly(seg, os_factor, 1)
            y_u = np.tanh(drive * u + asym * (u * u)) / (drive + 1e-9)
            dn = signal.resample_poly(y_u, 1, os_factor)[:len(seg)] * rms
            o0 = s0 - a
            sat_ch[s0:s1] = dn[o0:o0 + (s1 - s0)]
        sat_ch *= (rms / (float(np.sqrt(np.mean(sat_ch ** 2))) + 1e-12))
        out_hi[:, ch] = (1.0 - wet) * x_hi[:, ch] + wet * sat_ch
    return x_lo + out_hi


def linear_phase_vocal_dance_tonal_lock(y, x_ref, sr, fir_taps=2049):
    """Zero-phase 2049-tap FIR tonal lock matching 35 Hz - 15.8 kHz mono PSD to x_ref (+/-3.5 dB cap)."""
    if len(y) < fir_taps or len(x_ref) < 2048:
        return y
    h_fir = vocal_dance_tonal_kernel(y, x_ref, sr, fir_taps)
    out = np.empty_like(y)
    for ch in range(2):
        out[:, ch] = signal.fftconvolve(y[:, ch], h_fir, mode="same")
    return out


def vocal_dance_tonal_kernel(y, x_ref, sr, fir_taps, limit_db=3.5, stereo=False, zero_mean=False):
    n_fft = 8192
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    log_f = np.log2(np.maximum(freqs, 20.0))
    anchors = np.array([45.0, 90.0, 175.0, 360.0, 750.0, 1600.0, 3400.0, 6800.0, 11200.0, 14800.0])

    nper = min(4096, len(x_ref), len(y))
    if nper < 16 or limit_db <= 0.0:
        h_fir = np.zeros(fir_taps, dtype=np.float64)
        h_fir[fir_taps // 2] = 1.0
        return h_fir
    if stereo:
        f_w, Pr = signal.welch(x_ref, sr, nperseg=nper, axis=0)
        _, Pp = signal.welch(y, sr, nperseg=nper, axis=0)
        Pr, Pp = Pr.mean(axis=1), Pp.mean(axis=1)
    else:
        f_w, Pr = signal.welch(0.5 * (x_ref[:, 0] + x_ref[:, 1]), sr, nperseg=nper)
        _, Pp = signal.welch(0.5 * (y[:, 0] + y[:, 1]), sr, nperseg=nper)
    if zero_mean:
        # Normalize total in-band power so section EQ matches tonal shape without riding loudness.
        band = (f_w >= 35.0) & (f_w <= 16000.0)
        if np.any(band):
            Pp = Pp * ((float(np.sum(Pr[band])) + 1e-20) / (float(np.sum(Pp[band])) + 1e-20))
    d_anc = np.zeros(len(anchors), dtype=np.float64)
    for i, fc in enumerate(anchors):
        m = (f_w >= fc * 0.76) & (f_w <= fc * 1.32)
        if np.any(m):
            raw = 10.0 * np.log10((np.sum(Pr[m]) + 1e-20) / (np.sum(Pp[m]) + 1e-20))
            d_anc[i] = float(np.clip(raw, -limit_db, limit_db))

    w = np.exp(-0.5 * ((log_f[:, None] - np.log2(anchors)[None, :]) / 0.56) ** 2)
    w /= (np.sum(w, axis=1, keepdims=True) + 1e-8)
    fade = np.clip((freqs - 30.0) / 20.0, 0.0, 1.0) * np.clip((16800.0 - freqs) / 1400.0, 0.0, 1.0)
    H = 10.0 ** (((w @ d_anc) * fade) / 20.0)
    h_full = np.fft.fftshift(np.fft.irfft(H, n=n_fft))
    mid, half = n_fft // 2, fir_taps // 2
    h_fir = h_full[mid - half:mid + half + 1] * signal.windows.blackman(fir_taps)
    return h_fir


def section_tonal_lock(y, ref, sr, grid_offset=0):
    """Interpolate local zero-mean stereo-linked EQs on a six-second grid with convolution halos."""
    if min(len(y), len(ref)) < 2049:
        return y.copy()
    hop = 6 * sr
    if grid_offset > 0:
        offset_y = int(round(grid_offset * (len(y) / max(len(ref), 1))))
        first_grid = (hop - (offset_y % hop)) % hop
        grid = np.arange(first_grid, len(y), hop)
        centers = np.unique(np.r_[0, grid, len(y) - 1])
    else:
        centers = np.unique(np.r_[np.arange(0, len(y), hop), len(y) - 1])
    out = np.zeros_like(y)
    ratio = len(ref) / len(y)
    for i, center in enumerate(centers):
        left = centers[max(0, i - 1)]
        right = centers[min(len(centers) - 1, i + 1)]
        # Keep the analysis window stable even at a partial last hop.
        a, b = max(0, center - hop), min(len(y), center + hop)
        rseg = ref[round(a * ratio):round(b * ratio)]
        rms = float(np.sqrt(np.mean(rseg ** 2))) if len(rseg) else 0.0
        # Prevent unstable EQ on tails and silence.
        limit = 3.5 * np.clip((rms - 0.0003) / 0.012, 0.0, 1.0)
        kernel = vocal_dance_tonal_kernel(y[a:b], rseg, sr, 2049, limit, stereo=True, zero_mean=True)
        lo, hi = max(0, left - 1024), min(len(y), right + 1025)
        filtered = signal.oaconvolve(y[lo:hi], kernel[:, None], mode="same", axes=0)
        pos = np.arange(left, right + 1)
        weights = np.where(pos < center, (pos - left) / max(center - left, 1),
                           (right - pos) / max(right - center, 1))
        weights[pos == center] = 1.0
        out[left:right + 1] += filtered[left - lo:right - lo + 1] * weights[:, None]
    return out


def source_air_mix(ref, sr):
    """Estimate air-band deficit with 50%-overlap stereo-invariant flatness and Parseval activity gating."""
    ref = np.asarray(ref, dtype=np.float64)
    if ref.ndim == 1:
        ref = ref[:, None]
    n = len(ref)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    win = max(512, min(4096, round(sr * 0.04)))
    hop = max(256, win // 2)
    starts = np.arange(0, n, hop)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    donor = (freqs >= 5500.0) & (freqs < 10000.0)
    air = (freqs >= 14000.0) & (freqs < min(21000.0, sr * 0.48))
    if air.sum() < 2 or donor.sum() < 2:
        return np.zeros(n, dtype=np.float64)
    hann = np.hanning(win)[:, None]
    parseval_scale = 2.0 / (win * float(np.sum(hann ** 2)))
    weights = np.zeros(len(starts), dtype=np.float64)
    for i, start in enumerate(starts):
        frame = ref[start:start + win]
        if len(frame) < win:
            frame = np.pad(frame, ((0, win - len(frame)), (0, 0)))
        spec_pow = np.abs(np.fft.rfft(frame * hann, axis=0)) ** 2
        # Stereo-invariant per-channel flatness (single-channel broadband noise -> exp(-gamma) ~= 0.561).
        donor_ch = spec_pow[donor, :]
        ch_power = np.mean(donor_ch, axis=0)
        ch_flat = np.exp(np.mean(np.log(donor_ch + 1e-20), axis=0)) / (ch_power + 1e-20)
        # A silent channel has no evidence about tonality. Weight by donor power
        # so moving a constant-power source across the stereo field keeps its mix.
        flatness = float(np.dot(ch_flat, ch_power) / max(np.sum(ch_power), 1e-20))

        psd = np.mean(spec_pow, axis=1)
        donor_mean = float(np.mean(psd[donor])) + 1e-20
        air_mean = float(np.mean(psd[air])) + 1e-20
        ratio_db = 10.0 * np.log10(air_mean / donor_mean)

        # Sample-rate-invariant donor-band RMS in dBFS via Parseval.
        donor_db = 10.0 * np.log10(parseval_scale * float(np.sum(psd[donor])) + 1e-20)
        deficit = np.clip((-18.0 - ratio_db) / 18.0, 0.0, 1.0)
        # Pull back strongly on sibilant/noisy frames (~0.56 flatness) without shutting off stereo mixes.
        tonal = 0.22 + 0.78 * np.clip((0.52 - flatness) / 0.34, 0.0, 1.0)
        # Gate out quiet noise floors and reverb tails below -56 dBFS; full activity above -38 dBFS.
        activity = np.clip((donor_db + 56.0) / 18.0, 0.0, 1.0)
        weights[i] = 0.85 * deficit * tonal * activity
    weights = np.convolve(np.pad(weights, 2, mode="edge"), [1, 2, 3, 2, 1], mode="valid") / 9.0
    centers = np.minimum(starts + win // 2, n - 1)
    return np.interp(np.arange(n), centers, weights)


def reference_aware_air(x, ref, sr, os_factor):
    if len(x) == 0 or (sr / 2.0) < 14200.0:
        return x
    mix = source_air_mix(ref, sr)
    if len(mix) == 0 or not np.any(mix):
        return x
    if len(mix) != len(x):
        mix = np.interp(np.linspace(0.0, len(mix) - 1, len(x)), np.arange(len(mix)), mix)
    enhanced = vocal_dance_hf_regenerate(x, sr, os_factor=os_factor)
    # Equal-power crossfade strictly above 11.2 kHz to prevent mid-blend treble dips.
    x_lo = signal.sosfiltfilt(signal.butter(4, 11200.0, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    x_hi = x - x_lo
    enh_hi = enhanced - x_lo
    theta = (0.5 * np.pi * np.clip(mix, 0.0, 1.0))[:, None]
    return x_lo + np.cos(theta) * x_hi + np.sin(theta) * enh_hi


ROOM_PRESETS = ("off", "reference", "balanced", "refined")
_ROOM_RATIO = 0.16
_ROOM_BANDS = ((30, 100), (100, 250), (250, 1000), (1000, 4000),
               (4000, 10000), (10000, 16000), (16000, 18500), (18500, 22000))


def _room_reflections(ir, sr, predelay_ms):
    """Lower the early instrument reflections by 1 dB, preserving total IR energy."""
    from scipy.optimize import brentq

    t = np.arange(len(ir)) / sr - predelay_ms / 1000
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.clip((t - 0.04) / 0.02, 0, 1))
    energy = np.sum(ir ** 2)

    def shaped(tail):
        return ir * (10 ** (-1 / 20) * (1 - ramp) + tail * ramp)[:, None]

    gain = brentq(lambda tail: np.sum(shaped(tail) ** 2) - energy, 1, 10)
    return shaped(gain)


def _room_return(stems, positions, sr, refined, drums):
    """Construct a wet-only stereo signal on the same time base as the master."""
    wet = np.zeros((len(positions), 2))
    sends = {"lead": .065, "backing": .105, "drums": .105, "percussion": .145, "bass": 0.}
    for vocals, decay, delay, low, high, seed in (
        (True, .86, 44 if refined else 37, 340, 9400, 824),
        (False, .32, 15, 285, 10600, 929),
    ):
        bus = np.zeros_like(wet)
        for name, stem in stems.items():
            role = individual_stem_role(name)
            if (role in ("lead", "backing")) == vocals:
                bus += sends.get(role, .068) * stem
        if not np.any(bus):
            continue
        ir = make_diffused_stereo_ir(sr, rt60_s=decay, predelay_ms=delay,
                                     hp_hz=low, lp_hz=high, seed=seed)
        if refined and not vocals:
            ir = _room_reflections(ir, sr, delay)
        tail = apply_stereo_ir(bus, ir, wet=1.) - bus
        sos = signal.butter(3, (low, high), fs=sr, btype="bandpass", output="sos")
        wet += signal.sosfiltfilt(sos, tail, axis=0)
        del bus, tail
    for ch in range(2):
        wet[:, ch] = lanczos_resample_variable(wet[:, ch], positions, a_lz=8)
    if drums is not None:
        events, strength = _stem_attacks(drums, sr)
        mapped = np.searchsorted(positions, events)
        valid = mapped < len(wet)
        _apply_attack_envelope(wet, mapped[valid], -8 * strength[valid], sr)
    return apply_edge_fade(wet, sr, ms=35)


def _room_power(audio, sr, channel="stereo"):
    """Six-second Welch band powers. Include a short final section without padding."""
    rows = []
    for start in range(0, len(audio), 6 * sr):
        block = audio[start:start + 6 * sr]
        if channel != "stereo":
            polarity = 1 if channel == "mid" else -1
            block = .5 * (block[:, :1] + polarity * block[:, 1:])
        f, p = signal.welch(block.astype(np.float32), sr, nperseg=min(4096, len(block)), axis=0)
        p = p.mean(axis=1)
        rows.append([p[(f >= lo) & (f < hi)].sum() for lo, hi in _ROOM_BANDS])
    return np.array(rows, dtype=np.float64)


def _room_correction(source, processed, band, low, high, air=False):
    total = source.sum(axis=1)
    active = (source[:, band] > total * 1e-4) & (total > total.max() * .001)
    error = 10 * np.log10((source[:, band] + 1e-20) / (processed[:, band] + 1e-20))
    if air:
        active &= error > .20
    return np.where(active, np.clip((.5 if air else .65) * error, low, high), 0.)


def _room_gain(db, n, sr, seconds=1):
    """Raised cosine, truncated safely if the last section ends inside a transition."""
    gain = np.repeat(db, 6 * sr)[:n]
    ramp = .5 - .5 * np.cos(np.linspace(0, np.pi, seconds * sr))
    for i in range(1, len(db)):
        a = i * 6 * sr - len(ramp) // 2
        width = min(len(ramp), n - a)
        gain[a:a + width] = db[i - 1] + (db[i] - db[i - 1]) * ramp[:width]
    return 10 ** (gain / 20) - 1


def _room_eq(y, sr, edges, taps, gain, channel="stereo"):
    """Add a zero-phase correction in place, leaving the complementary channel alone."""
    h = signal.firwin(taps, edges, window=("kaiser", 7.5), pass_zero=False, fs=sr)
    if channel == "stereo":
        for ch in range(2):
            y[:, ch] += gain * signal.oaconvolve(y[:, ch], h, mode="same")
    else:
        polarity = 1 if channel == "mid" else -1
        z = .5 * (y[:, 0] + polarity * y[:, 1])
        delta = gain * signal.oaconvolve(z, h, mode="same")
        y[:, 0] += delta
        y[:, 1] += polarity * delta


def _room_envelope(n, sr, events, amounts=None):
    """Protect the onset window from 2 ms before to 21 ms after each rise."""
    lead, early, hold, release = [round(t * sr / 1000) for t in (5, 2, 21, 17)]
    shape = np.r_[.5 - .5 * np.cos(np.linspace(0, np.pi, lead)), np.ones(early + hold),
                  .5 + .5 * np.cos(np.linspace(0, np.pi, release))]
    env = np.zeros(n)
    for i, event in enumerate(events):
        a = event - early - lead
        left, right = max(a, 0), min(a + len(shape), n)
        amount = 1. if amounts is None else amounts[i]
        np.maximum(env[left:right], shape[left - a:right - a] * amount, out=env[left:right])
    return env


def _room_hits(x, y, sr, loc, mapped, threshold, factor, cap):
    def peaks(audio, indices):
        db = [20 * np.log10(np.max(np.abs(audio[t - sr // 500:t + sr // 50])) + 1e-12)
              for t in indices]
        return np.asarray(db)

    a, b = peaks(x, loc), peaks(y, mapped)
    return np.where((a > -50) & (b > -50), np.clip(factor * (a - b - threshold), 0, cap), 0.)


def _room_mix(dry, wet, ref, sr, positions, drums):
    """Set the RMS ratio after ducking, filtering and fades, before summing."""
    wet_power = np.mean(wet ** 2)
    if wet_power < 1e-16:
        raise ValueError("Room presets need at least one audible non-bass stem")
    wet *= _ROOM_RATIO * np.sqrt(np.mean(dry ** 2) / wet_power)
    y = dry + wet
    if drums is not None:
        adjusted = y.copy()
        _preserve_mix_attacks(adjusted, ref, sr, positions, drums)
        y += .40 * (adjusted - y)
        del adjusted
    _room_eq(y, sr, (30, 100), 4097, 10 ** (.20 / 20) - 1)
    _room_eq(y, sr, 350, 1025, 10 ** (-.30 / 20) - 1, "side")
    return y


def _room_match(y, sr, target):
    """Level match before deriving controls so extra room energy cannot bias EQ or attacks."""
    loudness = _integrated_lufs(_bs1770_k_weight(y, sr), sr)
    y *= 10 ** (np.clip(target - loudness, -6., 6.) / 20)


def _room_restore(y, ref, sr, loc, mapped, consonants, controls, target):
    """Derive small corrections on the reference pass, and reuse them on the final pass."""
    n = len(y)
    mask = 1 - _room_envelope(n, sr, mapped)
    derive = not controls
    if derive:
        _room_match(y, sr, target)
        a, b = _room_power(ref, sr), _room_power(y, sr)
        controls["air"] = _room_correction(a, b, 5, 0, .20, air=True)
    _room_eq(y, sr, (10000, min(16000, .49 * sr)), 513,
             _room_gain(controls["air"], n, sr), "mid")
    if derive:
        _room_match(y, sr, target)
        b = _room_power(y, sr)
        controls["low_mid"] = _room_correction(a, b, 2, -.25, 0)
        controls["bass"] = _room_correction(a, b, 0, 0, .20)
        controls["hits"] = _room_hits(ref, y, sr, loc, mapped, 0, .80, .15)
    _room_eq(y, sr, (250, 1000), 1025, _room_gain(controls["low_mid"], n, sr) * mask)
    _room_eq(y, sr, (30, 100), 4097, _room_gain(controls["bass"], n, sr))
    y *= (10 ** (_room_envelope(n, sr, mapped, controls["hits"]) / 20))[:, None]
    if derive:
        _room_match(y, sr, target)
        for channel in ("mid", "side"):
            a, b = _room_power(ref, sr, channel), _room_power(y, sr, channel)
            if channel == "mid":
                controls["mid"] = _room_correction(a, b, 3, -.15, .15)
            else:
                controls["side"] = _room_correction(a, b, 3, -.20, 0)
                controls["side_low"] = _room_correction(a, b, 2, -.20, 0)
        controls["residual"] = _room_hits(ref, y, sr, loc, mapped, .20, .70, .10)
    g = _room_gain(controls["mid"], n, sr) * mask
    g *= 1 - _room_envelope(n, sr, consonants)
    _room_eq(y, sr, (1000, 4000), 513, g, "mid")
    _room_eq(y, sr, (1000, 4000), 513, _room_gain(controls["side"], n, sr) * mask, "side")
    _room_eq(y, sr, (250, 1000), 1025, _room_gain(controls["side_low"], n, sr) * mask, "side")
    y *= (10 ** (_room_envelope(n, sr, mapped, controls["residual"]) / 20))[:, None]


def _apply_room_preset(dry, ref, sr, positions, stems, preset):
    """Create all control values in memory from this song, with no intermediate exports."""
    if len(ref) < sr // 4 or np.mean(ref ** 2) < 1e-14:
        raise ValueError("Room presets require at least 250 ms of audible input")
    target = _integrated_lufs(_bs1770_k_weight(ref, sr), sr)
    _room_match(dry, sr, target)
    drums = None
    consonants = []
    hp = signal.butter(3, 2900, fs=sr, btype="highpass", output="sos")
    for name, stem in stems.items():
        role = individual_stem_role(name)
        if role == "drums":
            drums = stem if drums is None else drums + stem
        if role in ("lead", "backing"):
            events, _ = _stem_attacks(signal.sosfiltfilt(hp, stem, axis=0), sr)
            consonants.extend(np.searchsorted(positions, events))
    loc = _stem_attacks(drums, sr)[0] if drums is not None else np.array([], dtype=int)
    mapped = np.searchsorted(positions, loc)
    valid = ((loc > sr * .005) & (loc < len(ref) - .025 * sr)
             & (mapped > sr * .005) & (mapped < len(ref) - .025 * sr))
    loc, mapped = loc[valid], mapped[valid]
    controls = {}
    wet = _room_return(stems, positions, sr, False, drums)
    y = _room_mix(dry, wet.copy() if preset == "balanced" else wet, ref, sr, positions, drums)
    _room_restore(y, ref, sr, loc, mapped, consonants, controls, target)
    _room_match(y, sr, target)
    if preset == "reference":
        return y
    a, b = _room_power(ref, sr, "side"), _room_power(y, sr, "side")
    db = _room_correction(a, b, 4, -.75, 0)
    del y
    if preset == "refined":
        wet = _room_return(stems, positions, sr, True, drums)
    _room_eq(wet, sr, (4000, 10000), 513, _room_gain(db, len(dry), sr, seconds=3), "side")
    y = _room_mix(dry, wet, ref, sr, positions, drums)
    _room_restore(y, ref, sr, loc, mapped, consonants, controls, target)
    _room_match(y, sr, target)
    return y


def apply_full_mix_cleanup_vocal_dance(
    x, x_ref, sr, comb_firs, varispeed_pct=1.25, os_factor=8, no_limiter=False,
    seed=2026, *, section_tonal_matching=False, source_aware_treble=False, section_grid_offset=0,
    attack_source=None, room_preset="off", room_stems=None,
):
    y = apply_linear_phase_fir(x, comb_firs)
    if source_aware_treble:
        y = reference_aware_air(y, x_ref, sr, os_factor)
    else:
        y = vocal_dance_hf_regenerate(y, sr, xover_hz=11200.0, replace_frac=0.82, air_mix=1.06, os_factor=os_factor)
    left = (2600.0, 4100.0, 5400.0, 9100.0, 13600.0)
    right = (2600.0, 4100.0, 5850.0, 9800.0, 14500.0)
    if room_preset != "off":
        left = right = (2600.0, 4100.0, 5625.0, 9450.0, 14050.0)
    y = analog_allpass_cascade(y, sr, freqs_L=left, freqs_R=right, q=0.68)
    y = time_domain_slow_mastering_breath(y, sr, max_db=0.35, seed=seed)
    live_ir = make_diffused_stereo_ir(sr, rt60_s=0.14, predelay_ms=5.5, hp_hz=380.0, lp_hz=min(8200.0, sr * 0.42), seed=303)
    y = apply_stereo_ir(y, live_ir, wet=0.022)
    if not no_limiter:
        y = vocal_dance_multiband_glue(y, sr)
    y = dual_mono_console_eq_tolerance(y, sr)
    y = stereo_linked_lanczos8_timing_breath(
        y, sr, max_rate=0.0009, varispeed_pct=varispeed_pct, phrase_pct=0.0, bar_pct=0.0,
        seed=seed + 5145, return_positions=attack_source is not None,
    )
    if attack_source is not None:
        y, positions = y
    M = 0.5 * (y[:, 0] + y[:, 1])
    S = 0.5 * (y[:, 0] - y[:, 1])
    S_sub = signal.sosfiltfilt(signal.butter(4, 90.0, btype="lowpass", fs=sr, output="sos"), S)
    S_hi = signal.sosfiltfilt(signal.butter(4, 340.0, btype="highpass", fs=sr, output="sos"), S)
    S_mid = S - S_sub - S_hi
    S_out = (10.0 ** (-4.5 / 20.0)) * S_sub + S_mid + (10.0 ** (0.55 / 20.0)) * S_hi
    y = np.stack([M + S_out, M - S_out], axis=1)
    y = dual_mono_class_a_sheen(y, sr, os_factor=os_factor)
    if section_tonal_matching:
        y = section_tonal_lock(y, x_ref, sr, grid_offset=section_grid_offset)
    else:
        y = linear_phase_vocal_dance_tonal_lock(y, x_ref, sr, fir_taps=2049)
    y = np.stack([0.988 * y[:, 0] + 0.012 * y[:, 1], 0.988 * y[:, 1] + 0.012 * y[:, 0]], axis=1)
    if attack_source is not None:
        _preserve_mix_attacks(y, x_ref, sr, positions, attack_source)
    rng = np.random.default_rng(seed + 6650)
    N = len(y)
    for ch in range(2):
        w = rng.standard_normal(N)
        b_lp, a_lp = signal.butter(1, 3500.0, btype="lowpass", fs=sr)
        pink = signal.lfilter(b_lp, a_lp, w)
        pink *= (10.0 ** (-81.0 / 20.0)) / (np.sqrt(np.mean(pink ** 2)) + 1e-12)
        y[:, ch] += pink
    if room_preset != "off":
        return _apply_room_preset(y, x_ref, sr, positions, room_stems, room_preset)
    return y


def acoustic_gentle_glue(x, sr):
    """Ultra-gentle 3-band dynamic preservation for jazz, classical, and acoustic tracks (<=0.9 dB GR)."""
    b_lo = signal.sosfiltfilt(signal.butter(4, 180.0, btype="lowpass", fs=sr, output="sos"), x, axis=0)
    b_hi = signal.sosfiltfilt(signal.butter(4, 3800.0, btype="highpass", fs=sr, output="sos"), x, axis=0)
    b_mid = x - b_lo - b_hi

    def comp_band(sig, lp_hz, ratio, max_gr_db, pct):
        m = 0.5 * (sig[:, 0] + sig[:, 1])
        env = np.sqrt(np.maximum(signal.sosfilt(signal.butter(2, lp_hz, btype="lowpass", fs=sr, output="sos"), m ** 2), 1e-12))
        thr = float(np.percentile(env, pct)) + 1e-6
        g = np.clip(np.maximum(env / thr, 1.0) ** (1.0 / ratio - 1.0), 10.0 ** (-max_gr_db / 20.0), 1.0)
        g = signal.sosfilt(signal.butter(2, lp_hz * 1.5, btype="lowpass", fs=sr, output="sos"), g)
        return sig * g[:, None]

    return comp_band(b_lo, 4.5, 1.35, 0.7, 78) + comp_band(b_mid, 7.0, 1.40, 0.8, 76) + comp_band(b_hi, 11.0, 1.45, 0.9, 78)


def apply_full_mix_cleanup_acoustic(x, sr, comb_firs, varispeed_pct=0.0, os_factor=8, no_limiter=False, seed=2026):
    """Unplugged / orchestral / jazz full-mix chain (pitch-true 0.0% default varispeed, natural hall glue)."""
    y = apply_linear_phase_fir(x, comb_firs)
    y = hiphop_analog_hf_regenerate(y, sr, xover_hz=11800.0, air_mix=1.05, os_factor=os_factor)
    y = analog_allpass_cascade(y, sr, freqs_L=(3600.0, 6800.0, 11200.0, 15200.0),
                               freqs_R=(3950.0, 7400.0, 12000.0, 16100.0), q=0.68)
    y = time_domain_slow_mastering_breath(y, sr, max_db=0.38, seed=seed)
    hall_ir = make_diffused_stereo_ir(sr, rt60_s=0.34, predelay_ms=12.0, hp_hz=300.0, lp_hz=9600.0, seed=504)
    y = apply_stereo_ir(y, hall_ir, wet=0.038)
    if not no_limiter:
        y = acoustic_gentle_glue(y, sr)
    y = peaking_eq(y, sr, 210.0, 1.0, -0.6)
    y = peaking_eq(y, sr, 7500.0, 0.8, +0.6)
    y = stereo_linked_lanczos8_timing_breath(
        y, sr, varispeed_pct=varispeed_pct, phrase_pct=0.45, bar_pct=0.22, seed=seed + 7145
    )
    # Gentle elliptical <80 Hz tightening (-6 dB Side) + subtle M/S bloom so double bass & hall stay natural
    M = 0.5 * (y[:, 0] + y[:, 1])
    S = 0.5 * (y[:, 0] - y[:, 1])
    S_sub = signal.sosfiltfilt(signal.butter(4, 80.0, btype="lowpass", fs=sr, output="sos"), S)
    S_hi = signal.sosfiltfilt(signal.butter(4, 350.0, btype="highpass", fs=sr, output="sos"), S)
    S_mid = S - S_sub - S_hi
    S_out = (10.0 ** (-6.0 / 20.0)) * S_sub + S_mid + (10.0 ** (0.55 / 20.0)) * S_hi
    y = np.stack([M + S_out, M - S_out], axis=1)

    y = oversampled_class_a_sat(y, sr, drive=1.18, asym=0.018, wet=0.11, hp_protect_hz=100.0, ms_mode=True, os_factor=os_factor)
    y = np.stack([0.984 * y[:, 0] + 0.016 * y[:, 1], 0.984 * y[:, 1] + 0.016 * y[:, 0]], axis=1)
    rng = np.random.default_rng(seed + 7650)
    N = len(y)
    for ch in range(2):
        w = rng.standard_normal(N)
        b_lp, a_lp = signal.butter(1, 3500.0, btype="lowpass", fs=sr)
        pink = signal.lfilter(b_lp, a_lp, w)
        pink *= (10.0 ** (-81.0 / 20.0)) / (np.sqrt(np.mean(pink ** 2)) + 1e-12)
        y[:, ch] += pink
    return y


def apply_edge_fade(x, sr, ms=10.0):
    y = x.copy()
    n = int(round(sr * ms / 1000.0))
    fade = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, n)))[:, None]
    y[:n] *= fade
    y[-n:] *= fade[::-1]
    return y


def spectral_qa(x_orig, x_proc, sr, cliff_hz):
    n_cmp = min(len(x_orig), len(x_proc))
    x_orig, x_proc = x_orig[:n_cmp], x_proc[:n_cmp]

    def stats(x):
        M = 0.5 * (x[:, 0] + x[:, 1])
        fq, P = signal.welch(M, sr, nperseg=16384)
        Pd = 10.0 * np.log10(P + 1e-20)
        cm = (fq >= 2500.0) & (fq <= min(15000.0, sr * 0.4))
        rip_std = float(np.std(Pd[cm] - signal.medfilt(Pd[cm], 31)))
        e_lo = float(np.mean(Pd[(fq >= cliff_hz - 2000.0) & (fq < cliff_hz)]))
        e_hi = float(np.mean(Pd[(fq >= cliff_hz + 1000.0) & (fq < min(cliff_hz + 3500.0, sr / 2.0 - 200.0))]))
        lr = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])
        mono = float(10.0 * np.log10(np.mean((0.5 * (x[:, 0] + x[:, 1])) ** 2) / (np.mean(x ** 2) + 1e-12)))
        sos_hf = signal.butter(4, [6000.0, min(16000.0, sr * 0.44)], btype="bandpass", fs=sr, output="sos")
        hf = signal.sosfiltfilt(sos_hf, M)
        hf_crest = float(20.0 * np.log10((np.percentile(np.abs(hf), 99.9) + 1e-12) / (np.sqrt(np.mean(hf ** 2)) + 1e-12)))
        return rip_std, e_lo - e_hi, lr, mono, hf_crest, fq, P

    ro, co, lro, mo, hco, fq, Po = stats(x_orig)
    rp, cp, lrp, mp, hcp, _, Pp = stats(x_proc)
    bands = {}
    for lo, hi in [(30, 100), (100, 250), (250, 1000), (1000, 4000), (4000, 10000), (10000, 16000), (16000, 18500), (18500, 22000)]:
        if hi >= sr / 2.0:
            continue
        m = (fq >= lo) & (fq < hi)
        bands[f"{lo}-{hi}Hz"] = round(float(10.0 * np.log10((np.sum(Pp[m]) + 1e-20) / (np.sum(Po[m]) + 1e-20))), 2)
    return {
        "orig_ripple_std_db": round(ro, 2), "proc_ripple_std_db": round(rp, 2),
        "orig_cliff_drop_db": round(co, 1), "proc_cliff_drop_db": round(cp, 1),
        "orig_lr_corr": round(lro, 4), "proc_lr_corr": round(lrp, 4),
        "orig_mono_db": round(mo, 2), "proc_mono_db": round(mp, 2),
        "orig_hf_crest_db": round(hco, 2), "proc_hf_crest_db": round(hcp, 2),
        "band_deltas_db": bands,
    }


def parse_ranges(spec):
    return [(float(p.split("-")[0]), float(p.split("-")[1])) for p in spec.split(",")]


FIDELITY_MODES = ("auto", "84", "73", "classic", "rap", "smart")


def _fidelity_runner():
    """Resolve the bundled renderer without requiring it for single-file installs."""
    if __package__ == "deai_master":
        from .comparisons import mastering
    elif os.path.isfile(os.path.join(os.path.dirname(__file__), "deai_compare", "mastering.py")):
        from deai_compare import mastering
    else:
        return None
    return mastering


def process_track(
    input_path,
    out_dir,
    stems_dir=None,
    target_stem="auto",
    profile="auto",
    varispeed_pct=None,
    oversample=8,
    bpm=None,
    audition_ranges="auto",
    mode="audition",
    skip_stem_reamp=False,
    skip_mix_cleanup=False,
    no_limiter=False,
    also_float32=False,
    also_mp3=False,
    force_python_lufs=False,
    seed=2026,
    *,
    section_tonal_matching=False,
    source_aware_treble=False,
    individual_stems=False,
    transient_protection=False,
    room_preset="off",
    fidelity="auto",
    detail="off",
    preview_seconds=None,
    preview_start=None,
    compare_with=None,
    dashboard=False,
    preview_focus=None,
    difference=False,
    shootout=False,
    check_preview=None,
):
    """Core standalone processing entry point usable from CLI, batch mode, or local web UI."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    stem_base = os.path.splitext(os.path.basename(input_path))[0]
    fidelity = str(fidelity)
    if fidelity not in FIDELITY_MODES:
        raise ValueError(f"Unknown fidelity setting {fidelity!r}. Choose from {FIDELITY_MODES}")
    automatic = fidelity == "auto"
    manual = (individual_stems or transient_protection or section_tonal_matching
              or source_aware_treble or no_limiter or room_preset != "off"
              or skip_stem_reamp or skip_mix_cleanup)
    if detail not in ("off", "adaptive", "vocal-air", "natural-highs"):
        raise ValueError("Unknown high frequency detail mode")
    if mode != "preview" and (preview_start is not None or preview_seconds is not None or preview_focus):
        raise ValueError("--preview-start and --preview-seconds require --mode preview")
    if shootout and mode != "preview":
        raise ValueError("--shootout requires preview mode")
    if check_preview is not None and mode != "full":
        raise ValueError("--check-preview requires a full render")
    if mode == "preview" or compare_with is not None or dashboard or difference or check_preview is not None:
        if mode not in ("preview", "full"):
            raise ValueError("Use --mode preview or --mode full for a listening dashboard")
        if (manual or fidelity == "classic" or target_stem != "auto"
                or audition_ranges not in ("auto", None)):
            raise ValueError("Use a stock stem preset. For manual controls or audition ranges, use the original audition workflow.")
        if mode == "preview" and (also_float32 or also_mp3):
            raise ValueError("MP3 and float copies require --mode full")
        runner = _fidelity_runner()
        if runner is None:
            raise ValueError("Install the complete package or skill folder for Smart Preview and comparisons")
        from importlib import import_module
        return import_module(".listening", runner.__package__).run(
            input_path, out_dir, stems_dir, mode=mode, fidelity=fidelity, profile=profile,
            detail=detail, bpm=bpm, compare_with=compare_with, seconds=preview_seconds,
            start=preview_start, focus=preview_focus, difference=difference, varispeed=varispeed_pct, oversample=oversample,
            python_lufs=force_python_lufs, seed=seed, also_float32=also_float32,
            also_mp3=also_mp3, shootout=shootout, check_preview=check_preview)
    if detail != "off":
        if fidelity == "classic" or manual or not stems_dir:
            raise ValueError("Detail requires aligned stems and a compatible fidelity preset.")
        if automatic:
            fidelity = "smart" if profile == "auto" else "84"
            automatic = False
    candidate = (profile in ("auto", "vocal-dance") and stems_dir and not manual)
    if fidelity != "classic" and (not automatic or candidate):
        runner = _fidelity_runner()
        if runner is None:
            if not automatic:
                raise ValueError("Install the complete package or skill folder for this finish")
            print("Using classic processing because the comparison modules are unavailable.")
        else:
            result = runner.try_master(
                input_path, out_dir, stems_dir, fidelity=fidelity, profile=profile, detail=detail,
                varispeed_pct=varispeed_pct, room_preset=room_preset, oversample=oversample,
                skip_stem=skip_stem_reamp, skip_mix=skip_mix_cleanup, python_lufs=force_python_lufs,
                seed=seed, bpm=bpm, mode=mode, ranges=audition_ranges,
                also_float32=also_float32, also_mp3=also_mp3, started=t0,
            )
            if result is not None:
                return result

    lufs_backend = "python-bs1770" if (force_python_lufs or not _HAS_FFMPEG) else "ffmpeg-ebur128"
    os_factor = 4 if int(oversample) <= 4 else 8

    print(f"1. Loading original: {input_path} (loudness engine: {lufs_backend}, oversampling: {os_factor}x)")
    orig, sr = sf.read(input_path, dtype="float64")
    if orig.ndim == 1:
        orig = np.stack([orig, orig], axis=1)
    N = len(orig)

    stems, target_name, drums_stereo = None, None, None
    if stems_dir and os.path.isdir(stems_dir):
        stems, target_name, drums_stereo = read_stems_folder(orig, sr, stems_dir, target_stem)

    if profile == "auto":
        active_profile = detect_profile_from_stems(stems, sr=sr, orig=orig)
        route_src = "stems 2-16 kHz balance" if stems else "stereo-only heuristic"
    else:
        active_profile = profile
        route_src = "explicit"
    if room_preset not in ROOM_PRESETS:
        raise ValueError(f"Unknown room preset {room_preset!r}. Choose from {ROOM_PRESETS}")
    if room_preset != "off":
        if active_profile != "vocal-dance" or not stems or skip_stem_reamp or skip_mix_cleanup:
            raise ValueError("Room presets require Vocal Dance, aligned WAV stems and both processing passes")
        if varispeed_pct is not None and float(varispeed_pct) != 0:
            raise ValueError("Room presets require 0% varispeed")
        if sr < 32000 or len(orig) < sr // 4:
            raise ValueError("Room presets require at least 250 ms of audio at 32 kHz or higher")
        if any(a.shape != (N, 2) or not np.isfinite(a).all() for a in (orig, *stems.values())):
            raise ValueError("Room presets require finite mono or stereo audio")
        varispeed_pct = 0.
        individual_stems = transient_protection = True
        section_tonal_matching = source_aware_treble = True
    req_section_tone = bool(section_tonal_matching)
    req_source_treble = bool(source_aware_treble)
    use_vocal_bus = active_profile == "vocal-dance" and not skip_mix_cleanup
    section_tonal_matching = bool(req_section_tone and use_vocal_bus)
    source_aware_treble = bool(req_source_treble and use_vocal_bus)
    if transient_protection and not individual_stems:
        raise ValueError("Transient protection requires --individual-stems")
    if individual_stems and (active_profile != "vocal-dance" or skip_stem_reamp or not stems):
        raise ValueError("Individual processing requires Vocal Dance with active, aligned WAV stems")
    stem_stats = []
    variant = ""
    if section_tonal_matching:
        variant += "-Section-Tone"
    if source_aware_treble:
        variant += "-Source-Aware-Treble"
    if individual_stems:
        variant += "-Individual"
    if transient_protection:
        variant += "-Protected"
    if room_preset != "off":
        variant = f"-Room-{room_preset.title()}"
    stem_base += variant

    default_vs = {
        "electronic": 0.0,
        "vocal-dance": 1.25,
        "rock": 1.15,
        "hiphop": 1.10,
        "acoustic": 0.0,
    }.get(active_profile, 0.0)
    vs_pct = default_vs if varispeed_pct is None else float(varispeed_pct)

    bpm_val = float(bpm) if bpm else estimate_bpm(orig, sr, drums_stereo=drums_stereo)
    cliff_hz, cliff_drop = detect_hf_cliff_hz(orig, sr)
    opt_tags = []
    if room_preset != "off":
        opt_tags.append(f"room={room_preset} ({_ROOM_RATIO:.0%} RMS)")
    if individual_stems:
        opt_tags.append("individual-stems")
    if transient_protection:
        opt_tags.append("transient-protection")
    if no_limiter:
        opt_tags.append("no-limiter")
    if section_tonal_matching:
        opt_tags.append("section-tonal-matching")
    if source_aware_treble:
        opt_tags.append("source-aware-treble")
    opt_str = (", " + ", ".join(opt_tags)) if opt_tags else ""
    print(f"   {N/sr:.3f}s, {sr} Hz, stereo, BPM={bpm_val:.1f}, profile={active_profile} ({route_src}, varispeed={vs_pct:+.2f}%{opt_str}), HF cliff={cliff_hz:.0f} Hz (drop {cliff_drop:.1f} dB)")
    ignored_opts = []
    if req_section_tone and not section_tonal_matching:
        ignored_opts.append("--section-tonal-matching")
    if req_source_treble and not source_aware_treble:
        ignored_opts.append("--source-aware-treble")
    if ignored_opts:
        reason = "--skip-mix-cleanup is set" if skip_mix_cleanup else f"active profile is '{active_profile}' (Vocal Dance only)"
        print(f"   Note: ignoring {', '.join(ignored_opts)} because {reason}.")

    max_cut = {"vocal-dance": 2.8, "rock": 3.0, "hiphop": 3.0, "acoustic": 2.6}.get(active_profile, 2.4)
    comb_firs = build_linear_phase_comb_fir(orig, sr, max_cut_db=max_cut) if not skip_mix_cleanup else None

    if stems is not None and not skip_stem_reamp:
        if active_profile == "rock":
            print(f"2. Running 4-way exact Wiener split + {os_factor}x rock per-stem studio chains (Vocals, Drums, Guitar, Bass)...")
            working = reamp_stems_rock(orig, sr, stems, os_factor=os_factor)
        elif active_profile == "hiphop":
            print(f"2. Running 4-way exact Wiener split + {os_factor}x hip-hop per-stem studio chains (Vocals, Drums, Bass, Melodic)...")
            working = reamp_stems_hiphop(orig, sr, stems, os_factor=os_factor)
        elif individual_stems:
            print(f"2. Processing {len(stems)} individual stems on the original stereo mix...")
            working, stem_stats = reamp_individual_stems(
                orig, sr, stems, bpm_val, os_factor=os_factor, protect=transient_protection,
            )
        elif active_profile == "vocal-dance":
            print(f"2. Running 4-way exact Wiener split + {os_factor}x vocal-dance per-stem studio chains (Vocals, Drums, Bass, Synth/Melodic)...")
            working = reamp_stems_vocal_dance(orig, sr, stems, bpm_val, os_factor=os_factor)
        elif active_profile == "acoustic":
            print(f"2. Running 4-way exact Wiener split + {os_factor}x acoustic per-stem studio chains (Vocals, Keys/Strings, Acoustic, Bass)...")
            working = reamp_stems_acoustic(orig, sr, stems, os_factor=os_factor)
        else:
            print(f"2. Running 87.5%-overlap exact Wiener split (vocal-guarded) + {os_factor}x Lanczos-6 synth re-amp...")
            xs, xb = split_stems_wiener(orig, sr, stems, target_name)
            s_reamp = reamp_stem_time_domain(xs, sr, bpm_val, os_factor=os_factor)
            working = xb + s_reamp
            del xs, xb, s_reamp
    else:
        print("2. Stem re-amp skipped (processing full mix directly).")
        working = orig.copy()

    def run_mix_chain(w_seg, o_seg, seg_seed, grid_offset=0):
        if skip_mix_cleanup:
            return w_seg.copy()
        if active_profile == "rock":
            return apply_full_mix_cleanup_rock(w_seg, sr, comb_firs, varispeed_pct=vs_pct, os_factor=os_factor, no_limiter=no_limiter, seed=seg_seed)
        if active_profile == "hiphop":
            return apply_full_mix_cleanup_hiphop(w_seg, sr, comb_firs, varispeed_pct=vs_pct, os_factor=os_factor, no_limiter=no_limiter, seed=seg_seed)
        if active_profile == "vocal-dance":
            attack_source = None
            if transient_protection:
                attack_source = o_seg if drums_stereo is None else drums_stereo[grid_offset:grid_offset+len(o_seg)]
            room_stems = None
            if room_preset != "off":
                room_stems = {name: stem[grid_offset:grid_offset + len(o_seg)]
                              for name, stem in stems.items()}
            return apply_full_mix_cleanup_vocal_dance(
                w_seg, o_seg, sr, comb_firs, varispeed_pct=vs_pct, os_factor=os_factor,
                no_limiter=no_limiter, seed=seg_seed, section_tonal_matching=section_tonal_matching,
                source_aware_treble=source_aware_treble, section_grid_offset=grid_offset,
                attack_source=attack_source, room_preset=room_preset, room_stems=room_stems,
            )
        if active_profile == "acoustic":
            return apply_full_mix_cleanup_acoustic(w_seg, sr, comb_firs, varispeed_pct=vs_pct, os_factor=os_factor, no_limiter=no_limiter, seed=seg_seed)
        return apply_full_mix_cleanup_electronic(w_seg, o_seg, sr, comb_firs, varispeed_pct=vs_pct, os_factor=os_factor, seed=seg_seed)

    if mode == "audition":
        if not audition_ranges or audition_ranges.strip().lower() == "auto":
            ranges = select_auto_audition_ranges(orig, sr, stems=stems, target_name=target_name)
            print(f"   Auto-selected audition ranges (s): {ranges}")
        else:
            ranges = parse_ranges(audition_ranges)

        sil_1 = np.zeros((sr, 2), dtype=np.float64)
        sil_2 = np.zeros((2 * sr, 2), dtype=np.float64)
        pieces, report_pairs, cursor = [], [], 0.0

        for idx, (t_a, t_b) in enumerate(ranges):
            s0, s1 = int(round(t_a * sr)), min(N, int(round(t_b * sr)))
            o_seg = orig[s0:s1]
            w_seg = working[s0:s1]
            p_seg = run_mix_chain(w_seg, o_seg, seed + idx, grid_offset=s0)

            tmp_o = os.path.join(out_dir, f"_tmp_o_{idx}{variant}.wav")
            tmp_p = os.path.join(out_dir, f"_tmp_p_{idx}{variant}.wav")
            write_wav_24bit_tpdf(tmp_o, o_seg, sr, seed=100 + idx)
            lo, _, tpo = measure_lufs_lra_tp(tmp_o, force_python=force_python_lufs)
            p_seg = _match_and_protect_peaks(
                p_seg, sr, lo, tmp_p, os_factor=os_factor, no_limiter=no_limiter,
                force_python=force_python_lufs, rematch=False,
            )
            write_wav_24bit_tpdf(tmp_p, p_seg, sr, seed=300 + idx)
            lpm, _, tpp = measure_lufs_lra_tp(tmp_p, force_python=force_python_lufs)
            os.remove(tmp_o)
            os.remove(tmp_p)

            dur_o = len(o_seg) / sr
            dur_p = len(p_seg) / sr
            if idx > 0:
                pieces.append(sil_2)
                cursor += 2.0
            t_os = cursor
            pieces.append(apply_edge_fade(o_seg, sr))
            cursor += dur_o
            pieces.append(sil_1)
            cursor += 1.0
            t_ps = cursor
            pieces.append(apply_edge_fade(p_seg, sr))
            cursor += dur_p

            report_pairs.append({
                "source_range_s": [t_a, t_b],
                "orig_at_s": [round(t_os, 2), round(t_os + dur_o, 2)],
                "proc_at_s": [round(t_ps, 2), round(t_ps + dur_p, 2)],
                "orig_lufs": lo, "proc_lufs": lpm, "orig_tp": tpo, "proc_tp": tpp,
                "qa": spectral_qa(o_seg, p_seg, sr, cliff_hz),
            })

        out_wav = os.path.join(out_dir, f"{stem_base}-Reference-Master-Audition.wav")
        write_wav_24bit_tpdf(out_wav, np.concatenate(pieces, axis=0), sr, seed=seed)
        result = {
            "mode": "audition",
            "fidelity": "classic",
            "profile": active_profile,
            "oversample": os_factor,
            "varispeed_pct": vs_pct,
            "no_limiter": bool(no_limiter),
            "section_tonal_matching": section_tonal_matching,
            "source_aware_treble": source_aware_treble,
            "individual_stems": individual_stems,
            "transient_protection": transient_protection,
            "room_preset": room_preset,
            "room_rms_ratio": _ROOM_RATIO if room_preset != "off" else 0.,
            "stem_details": stem_stats,
            "output_wav": out_wav,
            "bpm": bpm_val,
            "lufs_backend": lufs_backend,
            "elapsed_s": round(time.time() - t0, 1),
            "pairs": report_pairs,
        }
        print(f"\nWrote audition WAV ({cursor:.2f}s, 24-bit TPDF/{sr}Hz, profile={active_profile}, {os_factor}x OS{opt_str}): {out_wav}")
        print(json.dumps(report_pairs, indent=2))
        return result

    print(f"3. Running {active_profile} {os_factor}x Hi-Fi full-mix mastering chain across full track...")
    proc = run_mix_chain(working, orig, seed)
    del working

    tmp_o = os.path.join(out_dir, f"_tmp_full_orig{variant}.wav")
    tmp_p = os.path.join(out_dir, f"_tmp_full_proc{variant}.wav")
    write_wav_24bit_tpdf(tmp_o, orig, sr, seed=11)
    lo, lrao, tpo = measure_lufs_lra_tp(tmp_o, force_python=force_python_lufs)
    proc = _match_and_protect_peaks(
        proc, sr, lo, tmp_p, os_factor=os_factor, no_limiter=no_limiter,
        force_python=force_python_lufs, rematch=True,
    )

    out_wav = os.path.join(out_dir, f"{stem_base}-Reference-Analog-Master-24bit-{sr//1000}kHz.wav")
    write_wav_24bit_tpdf(out_wav, proc, sr, seed=seed)
    f32_wav = None
    if also_float32:
        f32_wav = os.path.join(out_dir, f"{stem_base}-Reference-Analog-Master-32f-{sr//1000}kHz.wav")
        sf.write(f32_wav, proc.astype(np.float32), sr, subtype="FLOAT")
    mp3_path = None
    if also_mp3:
        mp3_cand = os.path.join(out_dir, f"{stem_base}-Reference-Analog-Master-320kbps.mp3")
        mp3_path = write_clean_mp3(out_wav, mp3_cand, bitrate="320k")

    lpm, lrap, tpp = measure_lufs_lra_tp(out_wav, force_python=force_python_lufs)
    os.remove(tmp_o)
    os.remove(tmp_p)

    spot_dir = os.path.join(out_dir, f"spot_checks{variant}")
    os.makedirs(spot_dir, exist_ok=True)
    N_out = len(proc)
    total_s = N_out / sr
    spots = [
        ("intro", min(5.0, total_s * 0.05), 14.0),
        ("hook", min(32.0, total_s * 0.20), 14.0),
        ("verse", min(65.0, total_s * 0.35), 14.0),
        ("bridge", min(110.0, total_s * 0.56), 14.0),
    ]
    spot_files = {}
    for nm, ts, dur in spots:
        a, b = int(round(ts * sr)), min(N_out, int(round((ts + dur) * sr)))
        sp = os.path.join(spot_dir, f"spot_{nm}.wav")
        sf.write(sp, proc[a:b], sr, subtype="PCM_16")
        spot_files[nm] = sp

    summary = {
        "mode": "full",
        "fidelity": "classic",
        "profile": active_profile,
        "oversample": os_factor,
        "varispeed_pct": vs_pct,
        "no_limiter": bool(no_limiter),
        "section_tonal_matching": section_tonal_matching,
        "source_aware_treble": source_aware_treble,
        "individual_stems": individual_stems,
        "transient_protection": transient_protection,
        "room_preset": room_preset,
        "room_rms_ratio": _ROOM_RATIO if room_preset != "off" else 0.,
        "stem_details": stem_stats,
        "output_wav": out_wav,
        "float32_wav": f32_wav,
        "mp3_path": mp3_path,
        "spot_checks": spot_files,
        "bpm": bpm_val,
        "lufs_backend": lufs_backend,
        "orig_duration_s": round(N / sr, 3),
        "duration_s": round(N_out / sr, 3),
        "sample_rate": sr,
        "bit_depth": 24,
        "dither": "1-LSB TPDF",
        "orig_lufs": lo, "proc_lufs": lpm,
        "orig_lra": lrao, "proc_lra": lrap,
        "orig_tp_dbtp": tpo, "proc_tp_dbtp": tpp,
        "any_nan_or_inf": bool(np.isnan(proc).any() or np.isinf(proc).any()),
        "elapsed_s": round(time.time() - t0, 1),
        "qa": spectral_qa(orig, proc, sr, cliff_hz),
    }
    print(f"\nWrote full 24-bit TPDF reference master (profile={active_profile}, {os_factor}x OS{opt_str}): {out_wav}")
    print(json.dumps(summary, indent=2))
    return summary


def find_matching_stems_dir(wav_path):
    """Prefer an adjacent stem folder, then a matching ZIP."""
    base = os.path.splitext(wav_path)[0]
    for suffix in (" Stems", "_Stems", " stems", "_stems"):
        cand = base + suffix
        if os.path.isdir(cand):
            return cand
    for suffix in (" Stems.zip", "_Stems.zip", " stems.zip", "_stems.zip"):
        if os.path.isfile(base + suffix):
            return base + suffix
    return None


def main():
    ap = argparse.ArgumentParser(
        description="DeAI Audio (v2.17.0): Standalone Audio Cleanup & Linear-Phase Mastering CLI"
    )
    ap.add_argument("--version", action="version", version="%(prog)s 2.17.0")
    ap.add_argument("--input", help="Path to original stereo WAV or a folder of WAVs (batch mode)")
    runner = _fidelity_runner()
    importer = import_module(".smart_import", runner.__package__) if runner else None
    projects = import_module(".projects", runner.__package__) if runner else None
    if importer:
        importer.add_options(ap)
        projects.add_options(ap)
    else:
        ap.add_argument("--stems-dir", help="Optional folder of WAV stems")
        ap.set_defaults(stems_zip=None, preflight=False, auto_align=False, stem_role=[])
    split_group = ap.add_argument_group("Stereo stem splitter (beta, Node.js 22+)")
    split_group.add_argument("--split-stems", nargs="?", const="detailed", choices=("detailed", "quick"),
                             help="Separate one WAV locally before cleanup. Downloads missing models once.")
    split_group.add_argument("--split-only", action="store_true",
                             help="Save the four 24-bit WAVs and stop. Defaults to Detailed.")
    split_group.add_argument("--split-other", choices=("clean", "full"),
                             help="Use lower-bleed Clean (default when available) or Full for cleanup.")
    split_group.add_argument("--models-dir", help="Directory for verified Spleeter models")
    split_group.add_argument("--offline", action="store_true", help="Never download missing splitter models")
    ap.add_argument("--profile", choices=["auto", "electronic", "vocal-dance", "rock", "hiphop", "acoustic"], default="auto",
                    help="DSP profile: 'auto' (default, detects from stems or stereo mix), 'electronic', 'vocal-dance', 'rock', 'hiphop', or 'acoustic'")
    ap.add_argument("--target-stem", default="auto",
                    help="Target melodic stem substring for electronic profile ('auto' picks loudest non-core stem)")
    ap.add_argument("--varispeed-pct", type=float, default=None,
                    help="Tape varispeed %%. The 84, 73 and rap finishes require 0. "
                         "Classic defaults are 0 for electronic/acoustic, +1.25 for vocal-dance, "
                         "+1.15 for rock and +1.10 for hiphop.")
    ap.add_argument("--oversample", type=int, choices=[4, 8], default=8,
                    help="Internal oversampling factor for saturation & HF regeneration (default: 8 = 384 kHz; use 4 for faster batch runs)")
    ap.add_argument("--recommend-only", action="store_true",
                    help="Check one mix and its stems and print a preset and tempo suggestion without rendering.")
    ap.add_argument("--bpm", type=float, default=None, help="Track BPM (auto-estimated from Drums/mix if omitted)")
    ap.add_argument("--audition-ranges", default="auto", help="'auto' (default) or comma-separated start-end seconds, e.g. 5-19,105-119")
    ap.add_argument("--out-dir", default="./deai_out", help="Output directory (default: ./deai_out)")
    ap.add_argument("--mode", choices=["audition", "preview", "full"],
                    help="audition (default, full context), preview (short passage) or full")
    ap.add_argument("--preview-seconds", type=int, choices=(20, 24, 30),
                    help="Smart Preview length in seconds (default: 24)")
    ap.add_argument("--preview-start", type=float, metavar="SECONDS",
                    help="Start Smart Preview here instead of choosing a passage automatically")
    focus = ap.add_mutually_exclusive_group()
    focus.add_argument("--preview-focus", choices=("suggested", "vocals", "energy", "dynamics", "all"),
                       help="Focus a Smart Preview on vocal detail, energy or dynamics. All renders available focuses.")
    focus.add_argument("--preview-all", action="store_const", const="all", dest="preview_focus",
                       help="Prepare all available focused previews and an offline index")
    ap.add_argument("--shootout", action="store_true",
                    help="Compare Drum Match, Clean Blend and Rap Focus blind in Listen.html. "
                         "Defaults to all available focuses with detail off.")
    ap.add_argument("--check-preview", metavar="FOLDER",
                    help="Check a full render against a matching preview folder or session.json. "
                         "Implies --mode full and includes a local listening page.")
    ap.add_argument("--difference", action="store_true",
                    help="Include level-matched difference WAVs for monitoring in Listen.html")
    ap.add_argument("--inspect-stems", action="store_true",
                    help="Inspect the mix, stem sum and individual parts offline, then stop")
    ap.add_argument("--compare-with", choices=("84", "73", "rap", "adaptive", "natural-highs", "vocal-air"),
                    help="Add take B to a preview or full render. Detail options select Drum Match. "
                         "Defaults to preview when --mode is omitted.")
    ap.add_argument("--dashboard", action="store_true",
                    help="Write an offline listening page (included for previews and pairs). "
                         "Listening sessions use smart selection for Auto, 84 for Vocal Dance and "
                         "Rap Focus for Hip-Hop. Use --mode full to export the whole song.")
    ap.add_argument("--skip-stem-reamp", action="store_true", help="Ablation flag: skip stem re-amp pass")
    ap.add_argument("--skip-mix-cleanup", action="store_true", help="Ablation flag: skip full-mix cleanup pass")
    ap.add_argument("--section-tonal-matching", action="store_true",
                    help="Vocal Dance: match tonal balance locally on a six-second grid")
    ap.add_argument("--source-aware-treble", action="store_true",
                    help="Vocal Dance: adapt high-frequency regeneration to the original mix (experimental)")
    ap.add_argument("--detail", default="off", choices=("off", "adaptive", "natural-highs", "vocal-air"),
                    help="High Frequency Detail for Drum Match (default: off). Adaptive is opt-in and may leave detail off.")
    ap.add_argument("--fidelity", choices=FIDELITY_MODES, default="auto",
                    help="Smart follows a stem-based recommendation. Auto preserves previous defaults. Select 84 explicitly, "
                         "73 without drum correction, or classic for manual processing. "
                         "Use rap for Rap Focus with --profile hiphop or auto. Requires "
                         "FFmpeg and aligned 48 kHz stereo WAV stems including lead vocals and drums.")
    ap.add_argument("--room-preset", choices=ROOM_PRESETS, default="off",
                    help="Vocal Dance with aligned stems: 16%% room, 0%% varispeed, individual stems, "
                         "transient protection, section tone and source-aware treble")
    ap.add_argument("--individual-stems", action="store_true",
                    help="Vocal Dance: process each aligned stem separately against the original mix")
    ap.add_argument("--transient-protection", action="store_true",
                    help="Vocal Dance: protect individual stem attacks and match drum peaks (requires --individual-stems)")
    ap.add_argument("--no-limiter", action="store_true", help="Bypass mix-bus compression and final peak safety ceiling (wide dynamics for downstream mastering)")
    ap.add_argument("--also-float32", action="store_true", help="Also write an archival 32-bit float WAV in full mode")
    ap.add_argument("--mp3", action="store_true", help="Also encode a metadata-free 320 kbps MP3 in full mode (requires ffmpeg)")
    ap.add_argument("--python-lufs", action="store_true", help="Use built-in pure-Python BS.1770-4 loudness instead of ffmpeg")
    ap.add_argument("--seed", type=int, default=2026, help="Random seed")
    try:
        args = projects.parse(ap, sys.argv[1:]) if projects else ap.parse_args()
        if not args.input:
            ap.error("Supply --input or --project.")
        if projects:
            projects.check_save(args)
    except (ValueError, OSError, OverflowError) as exc:
        ap.error(str(exc))
    if args.shootout or args.check_preview is not None:
        if (args.inspect_stems or args.split_only or args.recommend_only or not runner
                or os.path.isdir(args.input)):
            ap.error("Use these listening options with one WAV and its stems or --split-stems.")
        if (args.varispeed_pct not in (None, 0) or args.bpm is not None and not 30 <= args.bpm <= 240
                or args.oversample != 8 or args.seed != 2026 or args.python_lufs or args.fidelity == "classic"
                or args.target_stem != "auto" or args.audition_ranges != "auto" or args.room_preset != "off"
                or args.skip_mix_cleanup or args.skip_stem_reamp or args.no_limiter or args.individual_stems
                or args.transient_protection or args.section_tonal_matching or args.source_aware_treble):
            ap.error("Use stock settings, zero varispeed and a tempo of 30–240 BPM for these comparisons.")
        if args.shootout:
            if (args.check_preview is not None or args.mode not in (None, "preview")
                    or args.fidelity not in ("smart", "auto") or args.profile != "auto"
                    or args.detail != "off" or args.compare_with or args.difference
                    or args.mp3 or args.also_float32):
                ap.error("--shootout compares all three stock previews. Omit preset, pair and export options.")
            if args.preview_start is None and not args.preview_focus:
                args.preview_focus = "all"
            args.mode = "preview"
        else:
            if not args.check_preview or args.mode not in (None, "full"):
                ap.error("Use --check-preview with a preview folder and --mode full.")
            args.mode = "full"
        args.dashboard = True
    if args.preview_focus and args.preview_start is not None:
        ap.error("Choose a focus or a manual start, not both.")
    preview_options = args.preview_seconds is not None or args.preview_start is not None or args.preview_focus
    if args.difference:
        args.dashboard = True
    if args.inspect_stems:
        if (not importer or args.split_only or args.preflight or args.recommend_only or args.mode
                or args.dashboard or args.compare_with or preview_options or args.mp3 or args.also_float32
                or os.path.isdir(args.input)):
            ap.error("Use --inspect-stems by itself with one WAV and matching stems or --split-stems.")
        if not (args.stems_dir or args.stems_zip or args.split_stems):
            ap.error("Supply matching stems or --split-stems to inspect.")
        args.dashboard = True
    args.mode = args.mode or ("preview" if preview_options or args.compare_with or args.dashboard else "audition")
    if args.recommend_only and (args.mode == "preview" or args.compare_with or args.dashboard or preview_options):
        ap.error("--recommend-only cannot render a preview or comparison")
    if preview_options and args.mode != "preview":
        ap.error("Preview timing options require --mode preview")
    if (args.compare_with or args.dashboard) and args.mode == "audition":
        ap.error("Use --mode full or --mode preview for a listening dashboard")
    if args.stems_zip:
        args.stems_dir = args.stems_zip
    if os.path.isdir(args.input) and (args.preflight or args.recommend_only or
                                      (args.stems_dir and os.path.isfile(args.stems_dir))):
        ap.error("Use one WAV with --preflight, --recommend-only or --stems-zip.")
    if args.preflight and args.recommend_only:
        ap.error("Choose either --preflight or --recommend-only.")
    if args.split_only or args.split_stems:
        if args.stems_dir or os.path.isdir(args.input):
            ap.error("Split one mix at a time. Omit --stems-dir to generate stems.")
        if args.split_only and (args.recommend_only or args.mode != "audition" or args.mp3 or args.also_float32):
            ap.error("Use --split-stems without --split-only to analyze or render.")
    elif args.models_dir or args.split_other:
        ap.error("--models-dir and --split-other require --split-only or --split-stems")

    def run_one(wav_path, track_out, stems_dir):
        job = argparse.Namespace(**vars(args))
        job.input, job.out_dir, job.stems_dir = wav_path, track_out, stems_dir
        try:
            if not importer and stems_dir and os.path.isfile(stems_dir):
                raise ValueError("Install the full package or skill to import ZIPs.")
            context = importer.prepare(job) if importer else nullcontext((wav_path, stems_dir, None))
            with context as (job.input, job.stems_dir, info):
                if job.preflight:
                    print(json.dumps(info, indent=2, allow_nan=False))
                    return
                _run_cli_job(ap, job, runner, importer)
                if projects and (args.save_project or args.save_preset):
                    parts = job.stems_dir if job.split_stems else stems_dir
                    projects.save(job, wav_path, parts, info)
        except (ValueError, OSError, RuntimeError, sf.SoundFileError, subprocess.CalledProcessError) as exc:
            ap.error(str(exc))

    if os.path.isdir(args.input):
        wavs = sorted(glob.glob(os.path.join(args.input, "*.wav")))
        if not wavs:
            raise FileNotFoundError(f"No .wav files found in folder: {args.input}")
        print(f"Batch mode: found {len(wavs)} WAV file(s) in {args.input}")
        for idx, wav_path in enumerate(wavs, 1):
            name = os.path.splitext(os.path.basename(wav_path))[0]
            stems_dir = args.stems_dir or find_matching_stems_dir(wav_path)
            track_out = os.path.join(args.out_dir, name)
            print(f"\n=== [{idx}/{len(wavs)}] {os.path.basename(wav_path)} (stems: {stems_dir or 'none'}) ===")
            run_one(wav_path, track_out, stems_dir)
    else:
        run_one(args.input, args.out_dir, args.stems_dir)


def _run_cli_job(ap, args, runner, importer):
    if args.split_only or args.split_stems:
        if runner is None:
            ap.error("Install the complete package or skill for stem splitting.")
        splitter = import_module(".splitter", runner.__package__)
        split = splitter.split(args.input, args.out_dir, mode=args.split_stems or "detailed",
                               other=args.split_other or "clean", models_dir=args.models_dir,
                               offline=args.offline)
        if args.split_only:
            print(json.dumps(importer.annotate(split), indent=2, allow_nan=False))
            return
        args.stems_dir = split["stems_dir"]
        if args.fidelity == "auto":
            args.fidelity = {"auto": "smart", "vocal-dance": "84", "hiphop": "rap"}.get(args.profile, "auto")
    if args.inspect_stems:
        inspector = import_module(".inspection", runner.__package__)
        inspector.inspect(args.input, args.stems_dir, args.out_dir)
        return
    if args.recommend_only:
        if os.path.isdir(args.input):
            ap.error("--recommend-only expects a single WAV and its stems.")
        if runner is None:
            ap.error("Install the complete package to analyze stems.")
        suggestion = import_module(".smart", runner.__package__).recommend(args.input, args.stems_dir)
        print(json.dumps(importer.annotate(suggestion), indent=2, allow_nan=False))
        return

    process_track(
        input_path=args.input,
        out_dir=args.out_dir,
        stems_dir=args.stems_dir,
        target_stem=args.target_stem,
        profile=args.profile,
        varispeed_pct=args.varispeed_pct,
        oversample=args.oversample,
        bpm=args.bpm,
        audition_ranges=args.audition_ranges,
        mode=args.mode,
        skip_stem_reamp=args.skip_stem_reamp,
        skip_mix_cleanup=args.skip_mix_cleanup,
        no_limiter=args.no_limiter,
        section_tonal_matching=args.section_tonal_matching,
        source_aware_treble=args.source_aware_treble,
        individual_stems=args.individual_stems,
        transient_protection=args.transient_protection,
        room_preset=args.room_preset,
        fidelity=args.fidelity, detail=args.detail,
        preview_seconds=args.preview_seconds, preview_start=args.preview_start,
        compare_with=args.compare_with, dashboard=args.dashboard,
        preview_focus=args.preview_focus, difference=args.difference,
        shootout=args.shootout, check_preview=args.check_preview,
        also_float32=args.also_float32,
        also_mp3=args.mp3,
        force_python_lufs=args.python_lufs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
