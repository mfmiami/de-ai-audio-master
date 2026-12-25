"""Shared entry point for full-context auditions and checked stem renders."""
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from . import dsp, metrics
from .common import SR, amp, meter, printed
from .render import DEFAULT_VERSION, MAX_LOUDNESS_ERROR, Session, Stems, UnsupportedLayout


def _check_setup(source, stems, profile, varispeed, room, oversample, skip, python_lufs, seed,
                 *, required_profile="vocal-dance"):
    if profile not in ("auto", required_profile):
        name = "Hip-Hop" if required_profile == "hiphop" else "Vocal Dance"
        return f"select the {name} profile or Auto"
    if not stems or not Path(stems).is_dir():
        return "supply aligned WAV stems"
    if room != "off" or skip:
        return "leave room presets off and both cleanup stages enabled"
    if varispeed is not None and float(varispeed) != 0:
        return "use 0% global varispeed"
    if not dsp._HAS_FFMPEG or python_lufs:
        return "use FFmpeg loudness metering"
    if oversample != 8 or seed != 2026:
        return "use 8x oversampling and the default seed (2026)"
    info = sf.info(source)
    if (info.samplerate != SR or info.channels != 2 or info.frames < 2 * SR):
        return "use 48 kHz stereo, at least 2 seconds"
    return None


def try_master(source, output, stems, *, fidelity, profile, varispeed_pct, room_preset,
               oversample, skip_stem, skip_mix, python_lufs, seed, bpm, mode, ranges,
               also_float32, also_mp3, started, detail="off"):
    """Only auto selection may fall back, and only before any processing starts."""
    manual_tempo = bpm is not None
    recommendation = None
    if fidelity == "smart":
        if profile != "auto":
            raise ValueError("Use the auto profile for smart preset selection")
        problem = _check_setup(source, stems, profile, varispeed_pct, room_preset, oversample,
                               skip_stem or skip_mix, python_lufs, seed)
        if problem:
            raise ValueError(f"Smart preset: {problem}")
        from .smart import recommend
        recommendation = recommend(source, stems)
        fidelity = {101: "rap", 84: "84", 73: "73"}[recommendation["version"]]
        print(f"Suggested {recommendation['preset']}. {recommendation['reason']}")
        if bpm is None:
            bpm = recommendation["bpm"]
    elif fidelity in ("84", "73", "rap") and bpm is None and stems and Path(stems).is_dir():
        if sf.info(source).frames >= 12 * SR:
            from .smart import recommend
            recommendation = recommend(source, stems)
            bpm = recommendation["bpm"]
    if recommendation:
        if manual_tempo:
            print(f"Manual tempo {bpm:g} BPM. Estimate {recommendation['bpm']:g} BPM.")
        else:
            print(f"Tempo {bpm:g} BPM. {recommendation['tempo_note']}")
    from . import detail_choice
    selected = 101 if fidelity == "rap" else DEFAULT_VERSION if fidelity == "auto" else int(fidelity)
    if detail != "off" and not recommendation:
        from .smart import recommend
        recommendation = recommend(source, stems)
    choice = detail_choice.resolve(detail, selected, (recommendation or {}).get("detail", {}))
    if fidelity == "rap":
        # Only explicit Rap Focus or smart selection can render this finish.
        from . import rap
        return rap.master(source, output, stems, profile=profile, varispeed=varispeed_pct,
                          room=room_preset, oversample=oversample, skip=skip_stem or skip_mix,
                          python_lufs=python_lufs, seed=seed, bpm=bpm, mode=mode, ranges=ranges,
                          also_float32=also_float32, also_mp3=also_mp3, started=started,
                          recommendation=recommendation, detail=choice if detail != "off" else None)
    automatic = fidelity == "auto"
    version = DEFAULT_VERSION if automatic else int(fidelity)
    problem = _check_setup(source, stems, profile, varispeed_pct, room_preset, oversample,
                           skip_stem or skip_mix, python_lufs, seed)
    if not problem:
        try:
            tracks = Stems(stems, sf.info(source).frames, source)
        except UnsupportedLayout as exc:
            problem = str(exc)
    if problem:
        if not automatic or detail != "off":
            raise ValueError(f"Vocal Dance {version}: {problem}")
        print(f"Using Classic. Vocal Dance {version}: {problem}")
        return None
    if automatic and profile == "auto" and dsp.detect_profile_from_stems(tracks, SR) != "vocal-dance":
        return None

    output = Path(output)
    if output.resolve() == Path(stems).resolve():
        raise ValueError("Keep the output directory separate from the stems")
    if mode not in ("audition", "full"):
        raise ValueError("Use audition or full mode")
    session = Session(source, stems, bpm)
    session.recommendation = recommendation
    if detail != "off":
        session.detail = choice
    label = f"{Path(source).stem}-Vocal-Dance-{version}"
    if choice["mode"] != "off":
        label += "-" + choice["name"].replace(" ", "-")
    if detail != "off":
        print(f"High Frequency Detail {choice['name']}. {choice['reason']}")
    print(f"Vocal Dance {version}, {session.bpm:g} BPM, 16% room, 0% global varispeed. "
          "Rendering the full song to preserve section and drum timing.")
    if mode == "full":
        result = _full(session, version, output, label, also_float32, also_mp3)
    else:
        result = _audition(session, version, output, label, ranges)
    if recommendation:
        result["recommendation"] = recommendation
    if detail != "off":
        result["detail"] = choice
    result.update(mode=mode, profile="vocal-dance", fidelity=str(version), bpm=session.bpm,
                  varispeed_pct=0., no_limiter=True, oversample=8, room_preset="off",
                  room_rms_ratio=.16, individual_stems=True, transient_protection=True,
                  section_tonal_matching=True, source_aware_treble=True,
                  stem_details=session.stem_details, lufs_backend="ffmpeg-ebur128",
                  elapsed_s=round(time.time() - started, 1))
    from .smart_import import annotate
    annotate(result)
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


def _new_name(directory, label, suffixes):
    """Keep prior takes when repeating a render in the CLI or the same UI job."""
    count = 1
    while True:
        name = label if count == 1 else f"{label}-{count}"
        if all(not (directory / (name + s)).exists() and not (directory / (name + s)).is_symlink()
               for s in suffixes):
            return name
        count += 1


def _full(session, version, directory, label, also_float32, also_mp3):
    name = _new_name(directory, label, ("-24bit-48kHz.wav", "-24bit-48kHz.json",
                                         "-spots", "-32f.wav", "-320kbps.mp3"))
    wav = directory / f"{name}-24bit-48kHz.wav"
    report = wav.with_suffix(".json")
    stats = session.export_to(version, wav, report)
    # The 24-bit file already has the comparison renderer's dither and safety checks.
    # Read only the short excerpts unless a float copy was explicitly requested.
    spots = directory / f"{name}-spots"
    spots.mkdir()
    files = {}
    duration = len(session.x) / SR
    with sf.SoundFile(wav) as audio:
        for part, at in (("intro", .05), ("hook", .2), ("verse", .35), ("bridge", .56)):
            audio.seek(round(at * len(audio)))
            path = spots / f"spot_{part}.wav"
            sf.write(path, audio.read(14 * SR), SR, subtype="PCM_16")
            files[part] = str(path)
        float_path = None
        if also_float32:
            float_path = str(directory / f"{name}-32f.wav")
            audio.seek(0)
            with open(float_path, "xb") as stream:
                sf.write(stream, audio.read(dtype="float32"), SR, format="WAV", subtype="FLOAT")
    mp3 = None
    if also_mp3:
        mp3 = dsp.write_clean_mp3(str(wav), str(directory / f"{name}-320kbps.mp3"), overwrite=False)
    meta = json.loads(report.read_text(encoding="utf-8"))
    result = dict(output_wav=str(wav), report_path=str(report), sha256=meta["sha256"],
                  max_offset_ms=meta["max_offset_ms"], peak_cents=meta["peak_cents"],
                  float32_wav=float_path, mp3_path=mp3, spot_checks=files,
                  orig_duration_s=duration, duration_s=duration, sample_rate=SR, bit_depth=24,
                  dither="1-LSB TPDF", orig_lufs=session.target, proc_lufs=stats["lufs"],
                  orig_lra=session.original["lra"], proc_lra=stats["lra"],
                  orig_tp_dbtp=session.original["dbtp"], proc_tp_dbtp=max(stats["dbtp"], stats["peak8"]),
                  any_nan_or_inf=False, qa=stats["spectral_qa"], metrics=stats)
    if "listening_guide" in meta:
        result["listening_guide"] = meta["listening_guide"]
    if "headroom" in stats:
        result.update(headroom=stats["headroom"], target_lufs=stats["headroom"]["target_lufs"])
    return result


def _ranges(x, ranges):
    """Convert times to source frames and reject empty selections before rendering."""
    if not ranges or ranges.strip().lower() == "auto":
        pairs = dsp.select_auto_audition_ranges(x, SR)
        if len(pairs) == 1 and pairs[0][0] == 0 and abs(pairs[0][1] - len(x) / SR) < .1:
            pairs = [(0, len(x) / SR)]
    else:
        try:
            if any(p.count("-") != 1 for p in ranges.split(",")):
                raise ValueError
            pairs = dsp.parse_ranges(ranges)
        except (ValueError, IndexError) as exc:
            raise ValueError("Use audition ranges like 5-19,32-46") from exc
    spans = []
    for start, end in pairs:
        if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end and start < len(x) / SR):
            raise ValueError("Use finite, increasing audition times")
        a, b = round(start * SR), round(min(end, len(x) / SR) * SR)
        if b - a < round(.4 * SR):
            raise ValueError("Each audition range needs at least 0.4 seconds of the song")
        spans.append((a, b))
    if not spans:
        raise ValueError("No audition ranges selected")
    return spans


def _pair(source, master, index):
    """Match audition playback only, leaving the full-length PCM untouched."""
    a, b = (dsp.apply_edge_fade(block, SR) for block in (source, master))
    original, processed = meter(a), meter(b)
    gain_db = original["lufs"] - processed["lufs"]
    if abs(gain_db) > 6:
        raise ValueError("Unexpected loudness difference in the selected audition range")
    b *= amp(gain_db)
    peak = max(original["dbtp"], processed["dbtp"] + gain_db,
               dsp._true_peak_db(a, 8), dsp._true_peak_db(b, 8))
    gain = amp(min(0., -1.05 - peak))
    a, b = (printed(block * gain, 3000 + 2 * index + j)
            for j, block in enumerate((a, b)))
    for z in (a, b):
        z[[0, -1]] = 0.
    ma, mb = meter(a), meter(b)
    if (max(ma["dbtp"], mb["dbtp"], dsp._true_peak_db(a, 8), dsp._true_peak_db(b, 8)) > -1.
            or abs(ma["lufs"] - mb["lufs"]) > MAX_LOUDNESS_ERROR):
        raise ValueError("Audition failed loudness or peak checks. Choose another range.")
    return a, b, ma, mb


def _audition(session, version, directory, label, ranges):
    spans = _ranges(session.x, ranges)
    y, pos, stats = session.checked_render(version)
    pieces, pairs = [], []
    cursor = 0
    for i, (a, b) in enumerate(spans):
        # Align the excerpt opening with the same musical moment in the master.
        start = min(int(np.searchsorted(pos, a)), len(y) - (b - a))
        orig, proc, ma, mb = _pair(session.x[a:b], y[start:start + b - a], i)
        if i:
            pieces.append(np.zeros((2 * SR, 2)))
            cursor += 2 * SR
        pieces.extend((orig, np.zeros((SR, 2)), proc))
        offset = cursor + len(orig) + SR
        pairs.append(dict(source_range_s=[a / SR, b / SR],
                          orig_at_s=[cursor / SR, (cursor + len(orig)) / SR],
                          proc_at_s=[offset / SR, (offset + len(proc)) / SR],
                          orig_lufs=ma["lufs"], proc_lufs=mb["lufs"],
                          orig_tp=ma["dbtp"], proc_tp=mb["dbtp"],
                          qa=metrics._spectral(orig, proc)["spectral_qa"]))
        cursor = offset + len(proc)

    name = _new_name(directory, label, ("-Audition.wav",))
    wav = directory / f"{name}-Audition.wav"
    # The excerpts already include a deterministic 24-bit dither pass.
    with ExitStack() as rollback:
        with wav.open("xb") as stream:
            rollback.callback(wav.unlink, missing_ok=True)
            with sf.SoundFile(stream, "w", SR, 2, format="WAV", subtype="PCM_24") as dst:
                for block in pieces:
                    dst.write(block)
        rollback.pop_all()
    result = dict(output_wav=str(wav), pairs=pairs)
    if "headroom" in stats:
        result["headroom"] = stats["headroom"]
    return result
