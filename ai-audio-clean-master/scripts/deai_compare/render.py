"""Shared Vocal Dance comparison renderer for the package and bundled scripts."""
from contextlib import ExitStack
from functools import cached_property
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from . import dsp
from . import clarity, contour, groove, harmonics, metrics, studio
from .common import SR, meter, positions, printed

VERSIONS = (7, *range(11, 41))


class Stems:
    """Load one stem at a time for the room bus and role-specific adjustments."""

    def __init__(self, directory, frames, source=None):
        self.directory = Path(directory)
        self.frames = frames
        self.files = sorted(p for p in self.directory.iterdir()
                            if not p.name.startswith(".") and p.suffix.lower() == ".wav"
                            and p.is_file())
        self.roles = {}
        for file in self.files:
            if source is not None and file.samefile(source):
                raise ValueError("Keep the source mix separate from the stems")
            info = sf.info(file)
            if (info.samplerate, info.frames, info.channels) != (SR, frames, 2):
                raise ValueError(f"Stem must match the stereo mix rate and length: {file.name}")
            self.roles.setdefault(dsp.individual_stem_role(file.name), []).append(file)
        for name in ("drums", "lead"):
            self.require(name)

    def require(self, role):
        files = self.roles.get(role, [])
        if len(files) != 1:
            raise ValueError(f"Expected one {role} stem, found {len(files)}")
        return files[0]

    def _read(self, file):
        audio, rate = sf.read(file)
        if rate != SR or audio.shape != (self.frames, 2) or not np.isfinite(audio).all():
            raise ValueError(f"Expected a finite, aligned stereo stem: {file.name}")
        return audio

    def __call__(self, role):
        return self._read(self.require(role))

    def items(self):
        for file in self.files:
            yield file.name, self._read(file)


class Session:
    """Share reference prints, keeping each experiment independent of render order."""

    def __init__(self, source, stems_dir, bpm, backbeat_start=0.):
        self.source = Path(source)
        self.x, rate = sf.read(self.source, always_2d=True)
        n = len(self.x)
        if rate != SR or self.x.shape[1] != 2 or n < 2 * SR or n % 960:
            raise ValueError("Use 48 kHz stereo, at least 2 s, with a whole number of 20 ms blocks")
        if not np.isfinite(self.x).all():
            raise ValueError("Non-finite source audio")
        if not 30 <= bpm <= 240 or not np.isfinite(backbeat_start) or backbeat_start < 0:
            raise ValueError("Use a tempo of 30–240 BPM and a nonnegative backbeat start")
        self.stem = Stems(stems_dir, n, self.source)
        self.bpm = bpm
        self.backbeat_start = backbeat_start
        self.pos = positions(n)
        self.target = meter(self.x)["lufs"]

    @cached_property
    def dry(self):
        return studio.dry_mix(self.x, self.stem, self.bpm, self.target)

    @cached_property
    def room(self):
        return dsp._room_return(self.stem, self.pos, SR, False, self.stem("drums"))

    def _studio(self, k):
        wet = self.room.copy()
        if k in range(35, 39):
            clarity.shape_room(k, wet, self.stem("lead"), self.pos)
        return studio.studio(self.dry, wet, self.x, self.stem("drums"), self.pos, self.target)

    @cached_property
    def control(self):
        return self._studio(7)

    def _optimize(self, k, y):
        return studio.optimize(k, y, self.x, self.stem("drums"), self.stem("lead"),
                               self.pos, self.target)

    @cached_property
    def optimized(self):
        return self._optimize(19, self.control.copy())

    @cached_property
    def clear(self):
        return self._print(33)[0]

    @cached_property
    def balanced(self):
        return self._print(34)[0]

    def _print(self, k):
        if k == 7:
            return self.control, self.pos
        if k == 19:
            return self.optimized, self.pos
        if k in range(11, 19):
            return self._optimize(k, self.control.copy()), self.pos
        if k in (39, 40):
            y, mapped, seed = groove.render(k, self.x, self.balanced, self.stem("drums"),
                                             self.pos, self.target, self.bpm, self.backbeat_start)
        elif k in range(20, 39):
            if 35 <= k <= 38:
                base = self._optimize(19, self._studio(k))
            elif k == 34:
                base = self.clear
            else:
                base = self.optimized.copy()
            stage = contour if k < 28 else harmonics if k < 33 else clarity
            y, mapped, seed = stage.render(k, self.x, base, self.stem, self.pos, self.target)
        else:
            raise ValueError(f"Unknown comparison number: {k}")
        return printed(y, seed), mapped

    def render(self, k):
        if k == 33:
            return self.clear, self.pos
        if k == 34:
            return self.balanced, self.pos
        return self._print(k)

    def export(self, k, directory):
        wav, report = output_paths(directory, k)
        if any(p.exists() or p.is_symlink() for p in (wav, report)):
            raise FileExistsError(f"An output for {k:02d} already exists")
        y, pos = self.render(k)
        stats = meter(y)
        stats["peak8"] = dsp._true_peak_db(y, 8)
        stats["clips"] = int(np.count_nonzero((y <= -1.) | (y >= 1. - 2**-23)))
        if (stats["clips"] or max(stats["dbtp"], stats["peak8"]) > -1.
                or abs(stats["lufs"] - self.target) > .05):
            raise ValueError(f"Comparison {k:02d} failed its peak or loudness check: {stats}")
        stats.update(metrics.measure(self.x, y, self.stem("drums"), self.stem("lead"), pos))
        # The decoded array already has 24-bit dither. Do not add it a second time.
        data = io.BytesIO()
        sf.write(data, y, SR, format="WAV", subtype="PCM_24")
        raw = data.getbuffer()
        if len(raw) != len(self.x) * 6 + 44 or raw[36:40] != b"data":
            raise ValueError("Expected a standard 44-byte WAV header")
        metadata = dict(version=k, bpm=self.bpm, varispeed_pct=0, wet_ratio=.16,
                        target_lufs=self.target, sample_rate=SR, frames=len(y),
                        max_offset_ms=float(np.max(abs(pos - np.arange(len(y)))) * 1000 / SR),
                        peak_cents=float(np.max(abs(1200 * np.log2(np.diff(pos))))),
                        sha256=hashlib.sha256(raw).hexdigest(), metrics=stats)
        if k == 40:
            metadata["backbeat_start"] = self.backbeat_start
        payload = json.dumps(metadata, allow_nan=False, indent=2) + "\n"
        _write_pair(wav, report, raw, payload)
        return stats


def _write_pair(wav, report, raw, payload):
    """Roll back only outputs created here if either write or close fails."""
    with ExitStack() as rollback:
        with wav.open("xb") as f:
            rollback.callback(wav.unlink, missing_ok=True)
            f.write(raw)
        with report.open("x", encoding="utf-8") as f:
            rollback.callback(report.unlink, missing_ok=True)
            f.write(payload)
        rollback.pop_all()


def output_paths(directory, k):
    base = Path(directory) / f"{k:02d}"
    return base.with_suffix(".wav"), base.with_suffix(".json")
