"""Import at the CLI boundary. Keep the processing engine and originals untouched."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from . import dsp, estimates, import_timing, rap, wave_import
from .common import SR
from .render import Stems

ROLE_NAMES = dict(lead="Lead Vocal", backing="Backing Vocals", drums="Drums", bass="Bass",
                  guitar="Guitar", keys="Keys", strings="Strings", brass="Brass",
                  synth="Synth", percussion="Percussion", other="Other")
_EXPORTED = re.compile(r" - (Vocals|Drums|Bass|Other(?: Clean| Full)?) - DeAI Audio 24bit(?: \(\d+\))?\.wav$", re.I)
# Per invocation, including nested jobs. Reports must never contain scratch paths.
_active = ContextVar("deai_import", default=None)


def annotate(record):
    info = _active.get()
    if info is not None:
        record["smart_import"] = info
    return record


def add_options(parser, *, required=False):
    group = parser.add_argument_group("Local WAV and stem import")
    paths = group.add_mutually_exclusive_group(required=required)
    paths.add_argument("--stems-dir", help="Matching WAV folder or ZIP. Batch also finds sibling stem sets.")
    paths.add_argument("--stems-zip", metavar="ZIP", help="ZIP of WAV stems, with a separate --input mix.")
    group.add_argument("--stem-role", action="append", default=[], metavar="WAV=ROLE",
                       help="Assign a stem by filename. Repeat for " + ", ".join(ROLE_NAMES) + ".")
    group.add_argument("--auto-align", action="store_true",
                       help="Apply checked timing corrections to temporary copies only.")
    group.add_argument("--preflight", "--estimate", action="store_true",
                       help="Print JSON for rates, roles, timing and estimated CPU time and RAM, then stop.")


def _roles(paths, assignments):
    index = {p.name.casefold(): p for p in paths}
    if len(index) != len(paths):
        raise ValueError("Choose distinct stem filenames.")
    roles = {}
    for spec in assignments:
        name, _, role = spec.rpartition("=")
        path = index.get(name.casefold())
        if path is None or role not in ROLE_NAMES or path in roles:
            raise ValueError(f"Invalid or repeated --stem-role {spec!r}. Use an exact WAV name and "
                             "one of " + ", ".join(ROLE_NAMES))
        roles[path] = role
    exported = [m[1] for p in paths if (m := _EXPORTED.search(p.name))]
    if sum(s.lower().startswith("other") for s in exported) > 1:
        raise ValueError("Choose one Other export. Clean and Full contain the same instruments.")
    rows = []
    for i, path in enumerate(paths, 1):
        part = _EXPORTED.search(path.name)
        detected = dsp.individual_stem_role(part[1] if part else path.name)
        role = roles.get(path, detected)
        label = path.name
        if role != detected:
            label = f"Assigned {i} {ROLE_NAMES[role]}.wav"
        elif part:
            label = f"{i} {part[1]}.wav"
        rows.append(dict(name=path.name, role=role, assigned=path in roles, engine_name=label))
    if len({r["engine_name"].casefold() for r in rows}) != len(rows):
        raise ValueError("A stem filename conflicts with an assigned role. Choose distinct filenames.")
    return rows


def _check_audio(path):
    for x in sf.blocks(path, blocksize=SR):
        if not np.isfinite(x).all() or np.max(np.abs(x)) > 16:
            raise ValueError(f"Invalid or extreme samples in {path.name}")


def _stage(source, paths, rows, root, report):
    mix_info = wave_import.inspect(source)
    if mix_info.frames < 2 * mix_info.samplerate:
        raise ValueError("Use a stereo WAV of at least two seconds.")
    mix = wave_import.convert(source, root / source.name, mix_info)
    n = sf.info(mix).frames
    report.update(mix=source.name, source_rate=mix_info.samplerate, source_frames=mix_info.frames,
                  sample_rate=SR, frames=n, stems=rows, corrections=[])
    converted = root / "converted"
    converted.mkdir()
    prepared = []
    for i, (path, row) in enumerate(zip(paths, rows)):
        if path.samefile(source):
            raise ValueError("Keep the mix separate from its stems.")
        info = wave_import.inspect(path)
        expected = (info.frames * SR + info.samplerate // 2) // info.samplerate
        if abs(expected - n) > 2 * SR:
            raise ValueError(f"{path.name} differs in length by over 2 seconds. Check the take.")
        row.update(source_rate=info.samplerate, source_frames=info.frames, frames=expected)
        prepared.append(wave_import.convert(path, converted / f"{i}.wav", info))
    return mix, prepared


def _review(mix, paths, folder, report, root):
    rows, n = report["stems"], report["frames"]
    lags = import_timing.offsets(mix, paths)
    changes = report["corrections"]
    for row, lag in zip(rows, lags):
        delta = n - row["frames"] + lag
        if not lag and delta in (0, -1):
            continue  # Stems independently checks a single silent tail frame.
        changes.append(dict(name=row["name"], shift_earlier_frames=lag,
                            shift_earlier_ms=round(lag * 1000 / SR, 4), end_pad_frames=delta))
    staging = bool(changes) or any(p.name != r["engine_name"] or p.parent != folder
                                   for p, r in zip(paths, rows))
    if staging:
        folder = root / "prepared"
        folder.mkdir()
        for path, row, lag in zip(paths, rows, lags):
            dst = folder / row["engine_name"]
            if lag or row["frames"] not in (n, n + 1):
                wave_import.correct(path, dst, lag, n)
            elif path.parent == root / "converted":
                path.rename(dst)
            else:
                # Only read original files. On systems without symlinks, copy them.
                try:
                    dst.symlink_to(path.resolve())
                except OSError:
                    shutil.copyfile(path, dst)
    return folder


def _validate(mix, folder, n):
    tracks = Stems(folder, n, mix)
    x, _ = sf.read(mix)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite mix samples")
    return rap.alignment(x, tracks)


def _classic(args, folder):
    if (hasattr(args, "versions") or args.recommend_only or args.split_only or args.split_stems
            or args.mode == "preview" or args.dashboard or args.compare_with or args.detail != "off"):
        return False
    if args.fidelity != "auto":
        return args.fidelity == "classic"
    return (not folder or args.profile not in ("auto", "vocal-dance") or args.room_preset != "off"
            or args.varispeed_pct not in (None, 0) or args.oversample != 8 or args.seed != 2026
            or args.python_lufs or any((args.section_tonal_matching, args.source_aware_treble,
                                        args.individual_stems, args.transient_protection, args.no_limiter,
                                        args.skip_stem_reamp, args.skip_mix_cleanup)))


def _native(source, paths, rows, report, args):
    """Inventory Classic sources at their native rate without changing the render route."""
    if args.auto_align or args.stem_role:
        raise ValueError("Role overrides and timing fixes require a stock stem preset.")
    info = sf.info(source)
    rate, n = info.samplerate, info.frames
    report.update(mix=source.name, source_rate=rate, source_frames=n, sample_rate=rate, frames=n,
                  stems=rows, corrections=[], applied=False, ready=True, route="classic")
    for path, row in zip(paths, rows):
        part = sf.info(path)
        if path.samefile(source) or (part.samplerate, part.frames) != (rate, n):
            raise ValueError(f"Classic needs separate stems at the same rate and length. Check {path.name}.")
        row.update(source_rate=rate, source_frames=n, frames=n, engine_name=path.name)
    if args.preflight:
        for path in [source, *paths]:
            _check_audio(path)
        report["estimate"] = estimates.estimate(n / rate, len(paths), args)


def _use_import(args, folder):
    if (args.preflight or args.auto_align or args.stem_role or args.stems_zip
            or (folder and folder.is_file()) or hasattr(args, "versions")
            or args.recommend_only or args.split_only or args.split_stems):
        return True
    return bool(folder and not _classic(args, folder))


@contextmanager
def prepare(args):
    """Return a session-scoped source, stem directory and serializable import report."""
    source = Path(args.input)
    folder = Path(args.stems_dir) if args.stems_dir else None
    if not _use_import(args, folder):
        yield args.input, args.stems_dir, None
        return
    if not folder and (args.stem_role or args.auto_align):
        raise ValueError("Use --stem-role or --auto-align with existing stems.")
    archive = bool(args.stems_zip or (folder and folder.is_file()))
    if archive and (not folder or not folder.is_file()):
        raise ValueError("Choose an existing ZIP of WAV stems.")
    if folder and not args.preflight and not archive and Path(args.out_dir).resolve() == folder.resolve():
        raise ValueError("Keep the output directory separate from the stems.")
    with TemporaryDirectory(prefix="deai-import-") as scratch:
        root = Path(scratch)
        paths = []
        if archive:
            folder = root / "archive"
            paths = wave_import.unpack(Path(args.stems_dir), folder)
        elif folder:
            paths = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")
                           and p.suffix.lower() == ".wav")
            if not paths:
                raise ValueError(f"No WAV stems found in {folder}")
        rows = _roles(paths, args.stem_role)
        if _classic(args, folder):
            report = dict(archive=archive, issues=[])
            _native(source, paths, rows, report, args)
            yield args.input, str(folder) if folder else None, report
            return
        issues = [f"Assign exactly one {key} stem with --stem-role FILE.wav={key}."
                  for key in ("lead", "drums") if sum(r["role"] == key for r in rows) != 1]
        automatic = (not (args.preflight or archive or args.auto_align or args.stem_role
                          or hasattr(args, "versions") or args.recommend_only or args.split_stems
                          or args.split_only or args.dashboard or args.compare_with)
                     and args.fidelity == "auto" and args.mode != "preview" and args.detail == "off")
        if automatic:
            info = sf.info(source)
            if (issues or info.channels != 2 or info.samplerate not in (44100, SR, 96000)
                    or info.frames < 2 * info.samplerate or any(sf.info(p).channels != 2 for p in paths)):
                yield args.input, args.stems_dir, None
                return
        report = dict(archive=archive, issues=issues if paths else [])
        splitting = getattr(args, "split_only", False) or getattr(args, "split_stems", None)
        if args.preflight and not paths and not splitting:
            report["issues"].append("Supply stems or use --split-stems with this preset.")
        mix, normalized = _stage(source, paths, rows, root, report)
        n = report["frames"]
        if splitting:
            from .splitter import _check_source
            _check_source(mix)
        if args.preflight:
            _check_audio(mix)
            for path in normalized:
                _check_audio(path)
            report["estimate"] = estimates.estimate(n / SR, len(paths), args)
            if splitting:
                from .splitter import _node
                try:
                    _node()
                except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    report["issues"].append(str(exc))
            if (not getattr(args, "split_only", False) and not getattr(args, "recommend_only", False)
                    and not report["estimate"]["ffmpeg"]):
                report["issues"].append("Install FFmpeg for stock preset rendering.")
        converted = report["source_rate"] != SR or any(r["source_rate"] != SR for r in rows)
        if paths and not issues:
            folder = _review(mix, normalized, folder, report, root)
            if args.preflight or args.auto_align or report["corrections"] or archive or converted or args.stem_role:
                report["alignment"] = _validate(mix, folder, n)
        elif paths and not args.preflight:
            raise ValueError(" ".join(issues))
        edits = report["corrections"]
        report["applied"] = bool(edits and args.auto_align and not args.preflight)
        report["ready"] = not report["issues"] and (not edits or report["applied"])
        if (args.preflight and report["ready"] and paths and getattr(args, "mode", None) == "preview"
                and not getattr(args, "split_stems", None)):
            from . import preview
            clips = preview.selections(mix, folder, getattr(args, "preview_seconds", None) or 24,
                                       getattr(args, "preview_start", None), getattr(args, "preview_focus", None))
            report["passages"] = clips
            if getattr(args, "shootout", False):
                report["shootout"] = dict(presets=[84, 73, 101], previews=3 * len(clips), detail="off")
        if args.preflight and report["ready"] and getattr(args, "check_preview", None):
            if splitting:
                report["preview_check"] = "Deferred until the generated stems are available."
            else:
                from . import listening
                report["preview_check"] = listening.check_plan(mix, folder, args)
        if not args.preflight:
            if edits and not args.auto_align:
                summary = ", ".join(c["name"] for c in edits)
                raise ValueError(f"Timing corrections available for {summary}. Review with --preflight, "
                                 "then use --auto-align to apply them to temporary copies.")
            if converted:
                print("Smart Import converted WAVs to 48 kHz in temporary storage.", file=sys.stderr)
            for change in edits:
                lag, delta = change["shift_earlier_frames"], change["end_pad_frames"]
                actions = []
                if lag:
                    actions.append(f"move {abs(lag)} frames {'earlier' if lag > 0 else 'later'}")
                if delta:
                    actions.append(f"{'pad' if delta > 0 else 'trim'} {abs(delta)} silent end frames")
                print(f"Aligned {change['name']} · " + ", ".join(actions), file=sys.stderr)
        token = _active.set(report)
        try:
            yield str(mix), str(folder) if folder else None, report
        finally:
            _active.reset(token)
