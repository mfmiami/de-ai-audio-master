"""Smart Preview and A/B listening sessions for the main CLI and portable skill."""
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from . import detail_choice, dsp, listen, mastering, preview, quality, rap, render, smart
from .common import SR, meter

PRESETS = {"84": 84, "73": 73, "rap": 101}


def _plans(fidelity, profile, detail, compare_with, recommendation):
    """Resolve both takes against one analysis, before rendering either one."""
    if fidelity == "auto":
        fidelity = {"auto": "smart", "vocal-dance": "84", "hiphop": "rap"}.get(profile)
    if fidelity == "smart" and profile != "auto":
        raise ValueError("Use the auto profile with smart selection")
    first = recommendation["version"] if fidelity == "smart" else PRESETS.get(fidelity)
    if first is None or profile not in ("auto", "hiphop" if first == 101 else "vocal-dance"):
        raise ValueError("Choose Auto or a profile compatible with take A (84, 73 or rap)")
    choices = [(first, detail)]
    if compare_with in PRESETS:
        choices.append((PRESETS[compare_with], "off"))
    elif compare_with in ("adaptive", "natural-highs", "vocal-air"):
        choices.append((84, compare_with))
    elif compare_with is not None:
        raise ValueError("Unknown comparison preset")
    plans = []
    for k, requested in choices:
        setting = detail_choice.resolve(requested, k, recommendation["detail"])
        if plans and (k, setting["mode"]) == (plans[0]["version"], plans[0]["detail"]["mode"]):
            raise ValueError("Both choices resolve to the same sound. Select another comparison.")
        name = smart.NAMES[k]
        if setting["mode"] != "off":
            name += " · " + setting["name"]
        plans.append(dict(name=name, version=k, detail=setting))
    return plans


def _peaks(path, columns=1200):
    """Small peak envelopes keep the player independent of browser audio decoding."""
    with sf.SoundFile(path) as src:
        stride = math.ceil(len(src) / columns)
        result = []
        for block in src.blocks(blocksize=128 * stride, dtype="float32"):
            values = np.max(np.abs(block), axis=1)
            result.extend(np.maximum.reduceat(values, np.arange(0, len(values), stride)).tolist())
        return [round(min(1., x), 6) for x in result]


def _copy_reference(source, path, start, frames):
    """Retain floating-point headroom without copying source metadata."""
    with sf.SoundFile(source) as src:
        subtype = "FLOAT" if src.subtype in {"FLOAT", "DOUBLE", "PCM_32"} else "PCM_24"
        with sf.SoundFile(path, "w", SR, 2, subtype=subtype) as ref:
            src.seek(start)
            for block in src.blocks(blocksize=SR, frames=frames):
                ref.write(block)
            if ref.tell() != frames:
                raise ValueError("The reference audio changed during rendering")
    return subtype


def _preview_take(folder, label, session, version, clip):
    y, pos, _ = session.checked_render(version)
    first = clip["start"] - clip["first"]
    stop = first + clip["frames"]
    part = y[first:stop]
    # Analyze only the audible selection. The context was checked independently.
    stats = meter(part)
    stats.update(peak8=dsp._true_peak_db(part, 8),
                 clips=int(np.count_nonzero((part <= -1) | (part >= 1 - 2**-23))),
                 quality=quality.analyze(session.x, y, session.stem, pos, first, stop))
    if stats["clips"] or max(stats["peak8"], stats["dbtp"]) > -1:
        raise ValueError("The preview exceeded its peak limit. Choose another passage.")
    path = folder / (label + "-Preview.wav")
    # checked_render already returns the final 24-bit samples.
    sf.write(path, part, SR, subtype="PCM_24")
    if path.stat().st_size != 44 + clip["frames"] * 6:
        raise ValueError("Unexpected preview WAV length")
    return dict(file=path.name, metrics=stats, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _session(source, stems, bpm, suggestion, k, clip):
    if clip:
        session = preview.session(source, stems, bpm, k, clip, suggestion)
    else:
        session = (rap.RapSession if k == 101 else render.Session)(source, stems, bpm)
    session.recommendation = suggestion
    return session


def _render(folder, label, session, plan, clip, also_float32, also_mp3):
    k = plan["version"]
    session.detail = plan["detail"]
    if clip:
        take = _preview_take(folder, label, session, k, clip)
    else:
        result = mastering._full(session, k, folder, label, also_float32, also_mp3)
        take = dict(file=Path(result["output_wav"]).name, report=Path(result["report_path"]).name,
                    sha256=result["sha256"], metrics=result["metrics"],
                    spots={key: str(Path(path).relative_to(folder)) for key, path in result["spot_checks"].items()})
        for key in ("float32_wav", "mp3_path"):
            if result[key]:
                take[key] = Path(result[key]).name
    return {**plan, **take, "frames": clip["frames"] if clip else len(session.x)}


def _save_folder(stage, output, name):
    # Render in private scratch space. Once every file is ready, claim a fresh
    # directory exclusively so simultaneous runs cannot replace an earlier take.
    for number in range(1, 100000):
        final = output / (name if number == 1 else f"{name}-{number}")
        # Windows rename refuses existing paths, even empty directories.
        if os.name == "nt":
            try:
                return stage.rename(final)
            except FileExistsError:
                continue
        try:
            final.mkdir()
        except FileExistsError:
            continue
        try:
            stage.replace(final)
        except OSError:
            final.rmdir()
            raise
        return final
    raise FileExistsError("Choose a new output directory")


def run(source, output, stems, *, mode, fidelity, profile, detail, bpm, compare_with, seconds, start,
        varispeed, oversample, python_lufs, seed, also_float32, also_mp3):
    source, output = Path(source), Path(output)
    problem = mastering._check_setup(source, stems, "auto", varispeed, "off", oversample,
                                     False, python_lufs, seed)
    if problem:
        raise ValueError("For a listening session, " + problem)
    if output.resolve() == Path(stems).resolve():
        raise ValueError("Keep the output directory separate from the stems")
    if bpm is not None and not 30 <= bpm <= 240:
        raise ValueError("Use a tempo of 30–240 BPM")
    suggestion = smart.recommend(source, stems)
    plans = _plans(fidelity, profile, detail, compare_with, suggestion)
    tempo = suggestion["bpm"] if bpm is None else bpm
    clip = None
    if mode == "preview":
        clip = preview.select(source, stems, 24 if seconds is None else seconds, start)
        print("Smart Preview uses a short passage. Full-song processing can sound different.")
    start_frame = clip["start"] if clip else 0
    frames = clip["frames"] if clip else sf.info(source).frames
    if fidelity == "smart" or (fidelity == "auto" and profile == "auto"):
        print(f"Suggested {suggestion['preset']}. {suggestion['reason']}")
    print(f"{start_frame / SR:g}–{(start_frame+frames) / SR:g} s · {tempo:g} BPM · 0% varispeed")
    suffix = "Preview" if clip else "Full"
    with TemporaryDirectory(prefix=".deai-", dir=output) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        original = {"file": "Original" + ("-Preview" if clip else "") + ".wav"}
        original["subtype"] = _copy_reference(source, stage / original["file"], start_frame, frames)
        # A stock 84/73 pair can share its cached three-band render. Keep
        # unrelated sessions sequential to release the first set of buffers.
        share = ({p["version"] for p in plans} == {73, 84}
                 and all(p["detail"]["mode"] == "off" for p in plans))
        takes = []
        session = None
        for letter, plan in zip("AB", plans):
            label = letter + "-" + plan["name"].replace(" · ", "-").replace(" ", "-")
            print(f"{letter} · {plan['name']}", flush=True)
            if plan["detail"]["requested"] == "adaptive":
                print(f"Adaptive selected {plan['detail']['name']}. {plan['detail']['reason']}")
            if session is None:
                session = _session(source, stems, tempo, suggestion, plan["version"], clip)
            if not takes:
                original["metrics"] = session.original
                if clip:
                    offset = clip["start"] - clip["first"]
                    original["metrics"] = meter(session.x[offset:offset + frames])
            take = _render(stage, label, session, plan, clip, also_float32, also_mp3)
            if not share or letter == "B":
                session = None
            stats = take["metrics"]
            print(f"  {stats['lufs']:.2f} LUFS · {max(stats['dbtp'], stats['peak8']):.2f} dBTP · "
                  f"{stats['clips']} clipped samples")
            for h in stats["quality"]["highlights"]:
                print(f"  {h['kind']} at {start_frame / SR + h['time']:.2f} s ({h['db']:+.2f} dB)")
            takes.append(take)
        report = dict(engine="2.13.0", mode=mode, sample_rate=SR, bit_depth=24,
                      frames=frames, start_frame=start_frame, source_frames=sf.info(source).frames,
                      bpm=tempo, varispeed_pct=0, original=original, recommendation=suggestion, takes=takes)
        if clip:
            report["preview"] = clip
        (stage / "session.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                            encoding="utf-8")

        def playable(item):
            return dict(item, peaks=_peaks(stage / item["file"]))

        page = listen.page(f"{source.stem} · {suffix}", playable(original),
                           [playable(t) for t in takes], start_frame=start_frame)
        (stage / "Listen.html").write_text(page, encoding="utf-8")
        final = _save_folder(stage, output, f"{source.stem}-{suffix}")
    report["dashboard_path"] = str(final / "Listen.html")
    report["report_path"] = str(final / "session.json")
    for take in takes:
        take["output_wav"] = str(final / take["file"])
        print(take["output_wav"])
    print(f"Listen locally at {report['dashboard_path']}\nSession report at {report['report_path']}")
    return report
