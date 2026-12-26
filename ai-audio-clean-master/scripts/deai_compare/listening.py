"""Smart Preview and A/B listening sessions for the main CLI and portable skill."""
from html import escape
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from . import consistency, detail_choice, guidance, listen, mastering, preview, rap, render, smart
from .projects import _digest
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
    first = clip["start"] - clip["first"]
    stop = first + clip["frames"]
    part, _, stats = session.checked_render(version, passage=(first, stop))
    path = folder / (label + "-Preview.wav")
    # checked_render already returns the final 24-bit samples.
    sf.write(path, part, SR, subtype="PCM_24")
    if path.stat().st_size != 44 + clip["frames"] * 6:
        raise ValueError("Unexpected preview WAV length")
    return dict(file=path.name, metrics=stats, sha256=_digest(path))


def _session(source, stems, bpm, suggestion, k, clip):
    if clip:
        span = {key: v for key, v in clip.items() if key not in ("focus", "fallback_for")}
        session = preview.session(source, stems, bpm, k, span, suggestion)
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


def check_plan(source, stems, args):
    """A dry run verifies the exact same files and settings as a checked render."""
    suggestion = smart.recommend(source, stems)
    plans = _plans(args.fidelity, args.profile, args.detail, args.compare_with, suggestion)
    tempo = suggestion["bpm"] if args.bpm is None else args.bpm
    rows = consistency.matches(args.check_preview, consistency.fingerprint(source, stems),
                               sf.info(source).frames, tempo, plans)
    return [dict(name=plans[r["index"]]["name"], start_frame=r["start_frame"], frames=r["frames"])
            for r in rows]


def run(source, output, stems, *, mode, fidelity, profile, detail, bpm, compare_with, seconds, start,
        varispeed, oversample, python_lufs, seed, also_float32, also_mp3, focus=None, difference=False,
        shootout=False, check_preview=None):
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
    if shootout:
        if (mode != "preview" or compare_with or profile != "auto" or fidelity not in ("auto", "smart")
                or difference or detail != "off" or check_preview is not None):
            raise ValueError("Use --shootout alone with the three stock presets and detail off.")
        plans = [_plans(p, "auto", "off", None, suggestion)[0] for p in PRESETS]
        if start is None and focus is None:
            focus = "all"
    else:
        plans = _plans(fidelity, profile, detail, compare_with, suggestion)
    tempo = suggestion["bpm"] if bpm is None else bpm
    identity = None
    checks = None
    if mode == "preview" or check_preview is not None:
        identity = consistency.fingerprint(source, stems)
    if check_preview is not None:
        checks = consistency.matches(check_preview, identity, sf.info(source).frames, tempo, plans)
    clips = [None]
    if mode == "preview":
        clips = preview.selections(source, stems, 24 if seconds is None else seconds, start, focus)
        print("Smart Preview uses a short passage. Full-song processing can sound different.")
    if fidelity == "smart" or (fidelity == "auto" and profile == "auto"):
        print(f"Suggested {suggestion['preset']}. {suggestion['reason']}")
    batch = focus == "all" and not shootout
    suffix = "Shootout" if shootout else "Previews" if batch else "Preview" if mode == "preview" else "Full"
    with TemporaryDirectory(prefix=".deai-", dir=output) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        results = []
        for clip in clips:
            name = clip["focus"] if batch else ""
            folder = stage / name
            if batch:
                folder.mkdir()
            if clip and clip.get("fallback_for"):
                print("No reliable focus for this length. Using one suggested passage.")
            info = _one(source, folder, stems, mode, plans, tempo, suggestion, clip,
                        also_float32, also_mp3, difference, identity, checks, shootout)
            results.append((name, info))
        if shootout:
            from . import review
            report = dict(engine=consistency.ENGINE, mode="preview", shootout=True, sample_rate=SR,
                          bpm=tempo, passages=[item for _, item in results])
            (stage / "session.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                                encoding="utf-8")
            review.shootout(stage, source.stem, report)
        elif batch:
            report = _index(stage, source, results)
        else:
            report = results[0][1]
        final = _save_folder(stage, output, f"{source.stem}-{suffix}")
    for name, item in results:
        for take in item["takes"]:
            take["output_wav"] = str(final / name / take["file"])
            print(take["output_wav"])
            if "difference" in take:
                print(f"Monitor only · {final / name / take['difference']['file']}")
    report["dashboard_path"] = str(final / "Listen.html")
    report["report_path"] = str(final / "session.json")
    if checks:
        report["check_path"] = str(final / report["preview_check"]["dashboard"])
        print(f"Compare the preview and final excerpts at {report['check_path']}")
    print(f"Listen locally at {report['dashboard_path']}\nSession report at {report['report_path']}")
    return report


def _index(stage, source, results):
    sections, links = [], []
    for name, info in results:
        at = info["start_frame"] / SR
        stop = at + info["frames"] / SR
        sections.append(dict(focus=name, start_frame=info["start_frame"], frames=info["frames"],
                             session=f"{name}/session.json", dashboard=f"{name}/Listen.html"))
        links.append(f'<a href="{name}/Listen.html">{name.title()} · {at:g}–{stop:g} s</a>')
    title = escape(source.stem)
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>Smart Preview · DeAI Audio</title>'
            '<style>body{font:1rem system-ui;max-width:44rem;margin:10vh auto;padding:1rem;'
            'background:#0c0f1d;color:#f6f4ff;overflow-wrap:anywhere}a{display:block;color:#79ebd7;'
            'border-radius:16px;background:#1e2036;margin-top:1rem;padding:1.2rem}a:hover{color:white}'
            '</style><body>DeAI Audio · Smart Preview<h1>'+title+'</h1>Choose a passage to compare.'
            + ''.join(links) + '</body></html>')
    (stage / "Listen.html").write_text(html, encoding="utf-8")
    report = dict(engine=consistency.ENGINE, mode="preview", sample_rate=SR, passages=sections)
    (stage / "session.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _difference(stage, original, take, label):
    """Attenuate to the quieter integrated level and reserve worst-case peak headroom."""
    ref, out = original["metrics"], take["metrics"]
    target = min(ref["lufs"], out["lufs"])
    a, b = [10 ** ((target - m["lufs"]) / 20) for m in (ref, out)]
    name = f"{label}-Difference.wav"
    with sf.SoundFile(stage / original["file"]) as x, sf.SoundFile(stage / take["file"]) as y:
        if len(x) != len(y) or y.channels != 2 or x.channels != 2 or x.samplerate != SR or y.samplerate != SR:
            raise ValueError("Difference monitoring needs matching stereo audio.")
        px, py = [max(float(np.abs(buf).max()) for buf in f.blocks(blocksize=SR)) for f in (x, y)]
        headroom = .95 / max(1, a * px + b * py)
        x.seek(0)
        y.seek(0)
        with sf.SoundFile(stage / name, "w", SR, 2, subtype="PCM_24") as dst:
            for block in x.blocks(blocksize=SR):
                dst.write((b * y.read(len(block)) - a * block) * headroom)
    return dict(file=name, original_gain=-a * headroom, take_gain=b * headroom, monitor_only=True)


def _one(source, stage, stems, mode, plans, tempo, suggestion, clip,
         also_float32, also_mp3, difference, identity, checks, shootout):
    start_frame = clip["start"] if clip else 0
    frames = clip["frames"] if clip else sf.info(source).frames
    print(f"{start_frame / SR:g}–{(start_frame+frames) / SR:g} s · {tempo:g} BPM · 0% varispeed")
    suffix = "Preview" if clip else "Full"
    original = {"file": "Original" + ("-Preview" if clip else "") + ".wav"}
    if not shootout:
        original["subtype"] = _copy_reference(source, stage / original["file"], start_frame, frames)
    # A stock 84/73 pair can share its cached three-band render. Keep
    # unrelated sessions sequential to release the first set of buffers.
    share = ({p["version"] for p in plans[:2]} == {73, 84}
             and all(p["detail"]["mode"] == "off" for p in plans))
    takes = []
    session = None
    for letter, plan in zip("ABC", plans):
        label = letter + "-" + plan["name"].replace(" · ", "-").replace(" ", "-")
        if shootout:
            label = clip.get("focus", "selection").title() + "-" + label
        print(f"{letter} · {plan['name']}", flush=True)
        if plan["detail"]["requested"] == "adaptive":
            print(f"Adaptive selected {plan['detail']['name']}. {plan['detail']['reason']}")
        if session is None:
            session = _session(source, stems, tempo, suggestion, plan["version"], clip)
        if not takes and not shootout:
            original["metrics"] = session.original
            if clip:
                offset = clip["start"] - clip["first"]
                original["metrics"] = meter(session.x[offset:offset + frames])
        take = _render(stage, label, session, plan, clip, also_float32, also_mp3)
        if not share or letter != "A":
            session = None
        stats = take["metrics"]
        print(f"  {stats['lufs']:.2f} LUFS · {max(stats['dbtp'], stats['peak8']):.2f} dBTP · "
              f"{stats['clips']} clipped samples")
        for h in stats["quality"]["highlights"]:
            print(f"  {h['kind']} at {start_frame / SR + h['time']:.2f} s ({h['db']:+.2f} dB)")
        takes.append(take)
    for i, take in enumerate(takes):
        peer = takes[1-i]["metrics"] if len(takes) == 2 else None
        guide = guidance.recommend(take["metrics"], peer, start_frame / SR)
        take["listening_guide"] = guide
        cue = guide["focus"]
        if guide["safety_warning"]:
            print("Check output peaks before using this take.")
        if cue:
            print(f"Review {'ABC'[i]} · {cue['label']} at {cue['song_seconds']:g} s. {cue['tip']}")
        if difference:
            take["difference"] = _difference(stage, original, take, "AB"[i])
    report = dict(engine=consistency.ENGINE, mode=mode, sample_rate=SR, bit_depth=24,
                  frames=frames, start_frame=start_frame, source_frames=sf.info(source).frames,
                  bpm=tempo, varispeed_pct=0, original=original, recommendation=suggestion, takes=takes)
    if identity:
        report["input_sha256"] = identity
    if clip:
        report["preview"] = clip
        for take in takes:
            take["preview_id"] = consistency.stamp(report, take)
    if shootout:
        del report["original"]
        return report
    if checks:
        from . import review
        report["preview_check"] = consistency.check(stage, source, stems, takes, checks)
        review.checks(stage, source.stem, report["preview_check"], tempo)
    from .smart_import import annotate
    annotate(report)
    (stage / "session.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n",
                                        encoding="utf-8")

    def playable(item):
        record = dict(item, peaks=_peaks(stage / item["file"]))
        if "sha256" not in record:
            record["sha256"] = _digest(stage / item["file"])
        if "difference" in item:
            diff = item["difference"]
            record["difference"] = dict(diff, peaks=_peaks(stage / diff["file"]),
                                        sha256=_digest(stage / diff["file"]))
        return record

    label = clip.get("focus", suffix).title() if clip else suffix
    page = listen.page(f"{source.stem} · {label}", playable(original),
                       [playable(t) for t in takes], start_frame=start_frame, checked=bool(checks))
    (stage / "Listen.html").write_text(page, encoding="utf-8")
    return report
