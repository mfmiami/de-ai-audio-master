"""Optional four-stem split for a single stereo WAV, shared by CLI and skill."""
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from .common import SR

_RUNNER = Path(__file__).with_name("split") / "run.mjs"
_MODES = {"detailed": "layered", "quick": "speedy"}
_FULL = ("Vocals.wav", "Drums.wav", "Bass.wav", "Other.wav")
_CLEAN = "Other Clean.wav"


def _node():
    binary = shutil.which("node")
    if binary and _RUNNER.is_file():
        version = subprocess.check_output([binary, "--version"], text=True)
        if int(version.strip().lstrip("v").split(".")[0]) >= 22:
            return binary
    raise ValueError("Stem splitting requires Node.js 22+ and the complete DeAI Audio package or skill.")


def _check_source(source):
    if not source.is_file() or source.stat().st_size > 240_000_000:
        raise ValueError("Choose one stereo WAV up to 240 MB for the beta splitter.")
    info = sf.info(source)
    if (info.format not in ("WAV", "WAVEX") or info.samplerate != SR or info.channels != 2
            or info.subtype not in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE")
            or not 2 * SR <= info.frames <= 320 * SR):
        raise ValueError("Use a 48 kHz stereo PCM or float WAV between 2 and 320 seconds.")
    return info.frames


def _check_exports(source, work, frames, stats):
    """Verify the printed Full set. Clean intentionally changes the backing."""
    scale = stats["scale"]
    if not 0 < scale <= 1 or stats["frames"] != frames:
        raise ValueError("Invalid stem scale or frame count.")
    clean = stats["isolation"]["active"]
    names = (*_FULL, _CLEAN) if clean else _FULL
    for name in names:
        info = sf.info(work / name)
        if (info.format, info.subtype, info.samplerate, info.channels, info.frames) != (
                "WAV", "PCM_24", SR, 2, frames):
            raise ValueError(f"Invalid stem export: {name}")
    peak = 0.
    with ExitStack() as stack:
        tracks = [stack.enter_context(sf.SoundFile(work / name)) for name in _FULL]
        for chunk in sf.blocks(source, blocksize=SR):
            residual = chunk * scale
            for track in tracks:
                residual -= track.read(len(chunk))
            if not np.isfinite(residual).all():
                raise ValueError("Non-finite samples in stem verification.")
            peak = max(peak, float(np.max(np.abs(residual))))
    # Includes decoder float32 rounding, the remainder and four 24-bit prints.
    if peak > 8 / 2**23:
        raise ValueError("Full stem sum failed the reconstruction check.")
    return peak


def _publish(work, output, label):
    # Reserve a fresh directory before moving files on the same filesystem.
    index = 1
    while True:
        dest = output / (label if index == 1 else f"{label}-{index}")
        try:
            dest.mkdir()
            break
        except FileExistsError:
            index += 1
    try:
        for name in ("stems", "alternate", "split.json"):
            if (work / name).exists():
                (work / name).rename(dest / name)
    except OSError:
        shutil.rmtree(dest)
        raise
    return dest


def split(source, output, *, mode="detailed", other="clean", models_dir=None, offline=False):
    """Write a reusable four-WAV folder and a separate alternate when available."""
    if mode not in _MODES or other not in ("clean", "full"):
        raise ValueError("Choose detailed or quick and clean or full.")
    source, output = Path(source).resolve(), Path(output).resolve()
    frames = _check_source(source)
    node = _node()
    cache = (Path(models_dir).expanduser() if models_dir else
             Path.home() / ".cache" / "deai-audio" / "spleeter-v1.4.0")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".splitting-", dir=output) as tmp:
        work = Path(tmp) / "audio"
        work.mkdir()
        cmd = [node, str(_RUNNER), str(source), str(work), _MODES[mode], str(cache.resolve()),
               "offline" if offline else "online"]
        result = subprocess.run(cmd, stdout=sys.stderr)
        if result.returncode:
            raise ValueError("Stem splitting failed. Check the message above for details.")
        report = work / "split.json"
        stats = json.loads(report.read_text(encoding="utf-8"))
        peak = _check_exports(source, work, frames, stats)
        selected = "full"
        stems = work / "stems"
        stems.mkdir()
        if stats["isolation"]["active"]:
            selected = other
            alternate = work / "alternate"
            alternate.mkdir()
            name = "Other.wav" if selected == "clean" else _CLEAN
            (work / name).rename(alternate / name)
        for name in work.glob("*.wav"):
            name.rename(stems / name.name)
        stats.update(beta=True, separation=mode, cleanupOther=selected,
                     fullSumPeakError=peak, sampleRate=SR, bitDepth=24)
        from .smart_import import annotate
        annotate(stats)
        report.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        folder = _publish(work, output, f"{source.stem}-Split-{mode.title()}")
    stems = folder / "stems"
    print(f"Generated stems (beta), Other {selected.title()}: {stems}", file=sys.stderr)
    return dict(stems_dir=str(stems), report_path=str(folder / "split.json"), frames=frames,
                separation=mode, other=selected, full_sum_peak_error=peak)
