"""Shared Vocal Dance comparison renderer for the package and bundled scripts."""
from collections.abc import Mapping
from contextlib import ExitStack
from copy import copy
from functools import cached_property
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from . import dsp, headroom
from . import clarity, contour, fidelity, groove, harmonics, metrics, studio
from .common import HeadroomError, SR, amp, meter, positions, printed
from .headroom import MAX_LOUDNESS_ERROR

DEFAULT_VERSION = 84
VERSIONS = (7, *range(11, 41), 42, 44, 49, 57, 58, 59, 69, 70, 73, 74, 75, 84)


class UnsupportedLayout(ValueError):
    """The classic engine can still handle some mono or partial stem sets."""


class Stems(Mapping):
    """Load one stem at a time for the room bus and role-specific adjustments."""

    def __init__(self, directory, frames, source=None):
        self.gain = 1.
        self.directory = Path(directory)
        self.frames = frames
        self.files = sorted(p for p in self.directory.iterdir()
                            if not p.name.startswith(".") and p.suffix.lower() == ".wav"
                            and p.is_file())
        self._by_name = {p.name: p for p in self.files}
        self.extra = set()
        self.roles = {}
        for file in self.files:
            if source is not None and file.samefile(source):
                raise ValueError("Keep the source mix separate from the stems")
            info = sf.info(file)
            if info.channels == 1 and (info.samplerate, info.frames) == (SR, frames):
                raise UnsupportedLayout(f"Use a stereo stem for this finish: {file.name}")
            if info.frames == frames + 1 and info.samplerate == SR and info.channels == 2:
                tail, _ = sf.read(file, start=frames)
                if np.any(tail != 0):
                    raise ValueError(f"Non-silent extra frame: {file.name}")
                self.extra.add(file.name)
            elif (info.samplerate, info.frames, info.channels) != (SR, frames, 2):
                raise ValueError(f"Stem must match the stereo mix rate and length: {file.name}")
            self.roles.setdefault(dsp.individual_stem_role(file.name), []).append(file)
        for name in ("drums", "lead"):
            self.require(name)

    def require(self, role):
        files = self.roles.get(role, [])
        if len(files) != 1:
            raise UnsupportedLayout(f"Expected one {role} stem, found {len(files)}")
        return files[0]

    def _read(self, file):
        audio, rate = sf.read(file)
        if file.name in self.extra and len(audio) == self.frames + 1 and not np.any(audio[-1]):
            audio = audio[:-1]
        if rate != SR or audio.shape != (self.frames, 2) or not np.isfinite(audio).all():
            raise ValueError(f"Expected a finite, aligned stereo stem: {file.name}")
        return audio

    def _load(self, file):
        # Apply the same gain to file and role lookups, including preview slices.
        audio = self._read(file)
        if self.gain != 1.:
            audio *= self.gain
        return audio

    def __call__(self, role):
        return self._load(self.require(role))

    def __iter__(self):
        return iter(self._by_name)

    def __len__(self):
        return len(self._by_name)

    def __getitem__(self, name):
        # Restrict reads to the same validated file list as the room pass.
        return self._load(self._by_name[name])


class Session:
    """Share reference prints, keeping each experiment independent of render order."""

    def __init__(self, source, stems_dir, bpm, backbeat_start=0.):
        self.source = Path(source)
        self.x, rate = sf.read(self.source, always_2d=True)
        n = len(self.x)
        if rate != SR or self.x.shape[1] != 2 or n < 2 * SR:
            raise ValueError("Use 48 kHz stereo, at least 2 s")
        if not np.isfinite(self.x).all():
            raise ValueError("Non-finite source audio")
        self.stem = Stems(stems_dir, n, self.source)
        self._setup(bpm, backbeat_start)

    def _setup(self, bpm, backbeat_start=0.):
        """Initialize the render timeline after loading a full mix or a preview."""
        if bpm is None:
            bpm = dsp.estimate_bpm(self.x, SR, self.stem("drums"))
        if not 30 <= bpm <= 240 or not np.isfinite(backbeat_start) or backbeat_start < 0:
            raise ValueError("Use a tempo of 30–240 BPM and a nonnegative backbeat start")
        self.bpm = float(bpm)  # Keep JSON identical for 128 from the UI and 128.0 from argparse.
        self.backbeat_start = backbeat_start
        self.pos = positions(len(self.x))
        self.original = meter(self.x)
        self.target = self.original["lufs"]
        self.stem_details = []
        self._edge_ms = {}

    @cached_property
    def dry(self):
        return studio.dry_mix(self.x, self.stem, self.bpm, self.target, details=self.stem_details)

    @cached_property
    def room(self):
        return dsp._room_return(self.stem, self.pos, SR, False, self.stem("drums"))

    def _studio(self, k, *, dry=None):
        wet = self.room.copy()
        if k in range(35, 39):
            clarity.shape_room(k, wet, self.stem("lead"), self.pos)
        if dry is None:
            dry = self.dry
        return studio.studio(dry, wet, self.x, self.stem("drums"), self.pos, self.target)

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

    @cached_property
    def matched(self):
        base, pos = self.render(38)
        return fidelity.matched(self.x, base, self.stem, pos, self.target)

    @cached_property
    def direct(self):
        return self._direct("standard")

    def _direct(self, blend):
        dry = fidelity.direct(self.x, self.dry, self.pos, self.target, blend=blend)
        base, pos = self._print(38, dry=dry)
        del dry
        matched = fidelity.matched(self.x, base, self.stem, pos, self.target)
        del base
        return fidelity.anchored(self.x, matched, self.stem, pos, self.target)

    def _print(self, k, *, dry=None):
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
                base = self._optimize(19, self._studio(k, dry=dry))
            elif k == 34:
                base = self.clear
            else:
                base = self.optimized.copy()
            stage = contour if k < 28 else harmonics if k < 33 else clarity
            y, mapped, seed = stage.render(k, self.x, base, self.stem, self.pos, self.target)
        else:
            raise ValueError(f"Unknown comparison number: {k}")
        return printed(y, seed), mapped

    def _fade(self, k, base):
        """Keep the longest fade pair that leaves the rest of the print on target."""
        for pair in ((12, 24), (6, 12), (3, 6), (1, 2)):
            y = fidelity.fade_edges(base, fade_ms=pair)
            if abs(meter(y)["lufs"] - self.target) <= MAX_LOUDNESS_ERROR:
                self._edge_ms[k] = pair
                return y
            del y
        raise ValueError(f"Comparison {k:02d} failed its loudness check at every fade length")

    @cached_property
    def three_band(self):
        direct = self._direct("three-band")
        base = fidelity.presence(57, self.x, direct, self.stem, self.pos, self.target)
        return self._fade(73, base)

    def render(self, k):
        if k == 84 and getattr(self, "detail", {}).get("mode", "off") != "off":
            from .detail import process
            return process(self, self.detail), self.pos
        if k == 84:
            y = fidelity.drum_body(self.x, self.three_band, self.stem, self.pos, self.target)
            return y, self.pos
        if k == 73:
            return self.three_band, self.pos
        if k in (74, 75):
            direct = self._direct("light") if k == 74 else self.direct
            base = fidelity.presence(57, self.x, direct, self.stem, self.pos, self.target)
            del direct
            y = fidelity.adaptive_warmth(self.x, base, self.stem, self.pos, self.target)
            del base
            return self._fade(k, y), self.pos
        if k in (69, 70):
            base, pos = self.render(59 if k == 69 else 57)
            return self._fade(k, base), pos
        if k == 59:
            base, pos = self.render(57)
            return fidelity.warm(self.x, base, self.stem, pos, self.target), pos
        if k == 49:
            return self.direct, self.pos
        if k in (57, 58):
            y = fidelity.presence(k, self.x, self.direct, self.stem, self.pos, self.target)
            return y, self.pos
        if k == 42:
            return self.matched, self.pos
        if k == 44:
            y = fidelity.anchored(self.x, self.matched, self.stem, self.pos, self.target)
            return y, self.pos
        if k == 33:
            return self.clear, self.pos
        if k == 34:
            return self.balanced, self.pos
        return self._print(k)

    def _working_copy(self, gain_db):
        """Reuse timing, alignment and paths, never a print from a different gain."""
        work = copy(self)
        for name in tuple(vars(work)):
            if isinstance(getattr(type(work), name, None), cached_property):
                delattr(work, name)
        work.stem = copy(self.stem)
        work.stem.gain = amp(gain_db)
        work.x = self.x * work.stem.gain
        work.target = meter(work.x)["lufs"]
        work._edge_ms = {}
        work.stem_details = []
        return work

    def checked_render(self, k, *, passage=None):
        """Check the full context, then protect the exact audio being exported."""
        work = self
        working_db, source_peak = 0., None
        detail = getattr(self, "detail", None)
        settings = detail.copy() if detail else None
        # An 84/73 pair shares the three-band base. Reuse its protected print
        # only when the base itself failed, never for an 84-only peak.
        shared = k in (73, 84) and (not settings or settings["mode"] == "off")
        saved = getattr(self, "_protected_base", None) if shared else None
        if saved is None:
            try:
                y, pos = self.render(k)
            except HeadroomError:
                # Leave the exception scope before retrying to release buffers
                # retained by the traceback from the failed pass.
                source_peak = dsp._true_peak_db(self.x, 8)
                working_db = min(-3., -5. - source_peak)
        else:
            working_db, source_peak, _ = saved
        if working_db:
            work = self._working_copy(working_db)
            if saved is not None:
                work.three_band = saved[2]
            else:
                print("Retrying with additional headroom for loud peaks.", flush=True)
            if settings:
                work.detail = settings
            try:
                y, pos = work.render(k)
            except HeadroomError as exc:
                raise ValueError("Peak protection could not produce a safe mix. "
                                 "Lower the mix and all stems together and retry.") from exc
            if settings:
                detail.clear()
                detail.update(work.detail)
            if saved is None:
                self.stem_details[:] = work.stem_details
                self._edge_ms.update(work._edge_ms)
                if shared and "three_band" not in vars(self) and "three_band" in vars(work):
                    self._protected_base = (working_db, source_peak, work.three_band)

        if y.shape != work.x.shape or not np.isfinite(y).all():
            raise ValueError(f"Comparison {k:02d} returned invalid audio or length")
        stats = headroom.measure(y)
        headroom.check_level(stats, work.target)
        target = work.target
        if passage is not None:
            from . import quality
            first, stop = passage
            # Cutting a preview can create a new peak at either boundary.
            # Measure the actual excerpt and keep the full context for cues.
            cues = quality.analyze(work.x, y, work.stem, pos, first, stop)
            y = y[first:stop]
            if first or stop != len(work.x):
                stats = headroom.measure(y)
            target = stats["lufs"]
        y, stats = headroom.finish(y, stats, target=target, restore_db=self.target - work.target,
                                   working_db=working_db, source_peak=source_peak)
        if passage is not None:
            stats["quality"] = cues
        if "headroom" in stats:
            change = stats["headroom"]["gain_db"]
            action = (f"lowered both channels by {-change:.2f} dB" if change < -.005
                      else "kept the original loudness target")
            print(f"Peak protection {action}. "
                  f"Output {stats['lufs']:.2f} LUFS, {max(stats['peak8'], stats['dbtp']):.2f} dBTP.")
        return y, pos, stats

    def export(self, k, directory):
        return self.export_to(k, *output_paths(directory, k))

    def export_to(self, k, wav, report):
        """Write one checked print and its measurements to two new paths."""
        if any(p.exists() or p.is_symlink() for p in (wav, report)):
            raise FileExistsError(f"An output for {k:02d} already exists")
        y, pos, stats = self.checked_render(k)
        # Read each stem once for the full report and the listening dashboard.
        stems = {role: self.stem(role) for role in ("drums", "lead")}
        reference = headroom.matched_reference(self.x, stats)
        stats.update(metrics.measure(reference, y, stems["drums"], stems["lead"], pos))
        if k in (73, 84, 101):
            from . import quality
            stats["quality"] = quality.analyze(reference, y, stems.__getitem__, pos)
        del stems, reference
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
        if "headroom" in stats:
            metadata.update(source_lufs=self.target, target_lufs=stats["headroom"]["target_lufs"],
                            headroom=stats["headroom"])
        if k in (49, 57, 58, 59, 69, 70, 74, 75):
            metadata["direct_processed_share"] = .065 if k == 74 else .12
        if k == 84:
            metadata["drum_band_hz"] = fidelity.DRUM_BAND_HZ
            metadata["drum_gain_limit_db"] = fidelity.DRUM_GAIN_LIMIT_DB
        if k in (73, 84):
            metadata["direct_crossovers_hz"] = fidelity.CROSSOVERS_HZ
            metadata["direct_processed_shares"] = fidelity.PROCESSED_SHARES
        if k in (69, 70, 73, 74, 75, 84):
            metadata["edge_fade_ms"] = self._edge_ms[73 if k == 84 else k]
        if k == 40:
            metadata["backbeat_start"] = self.backbeat_start
        if getattr(self, "recommendation", None):
            metadata["recommendation"] = self.recommendation
        if getattr(self, "detail", {}).get("requested", "off") != "off":
            metadata["detail"] = self.detail
        from .smart_import import annotate
        annotate(metadata)
        if "quality" in stats:
            from .guidance import recommend
            metadata["listening_guide"] = recommend(stats)
        metadata.update(self.finish_details(k))
        payload = json.dumps(metadata, allow_nan=False, indent=2) + "\n"
        _write_pair(wav, report, raw, payload)
        return stats

    def finish_details(self, k):
        """Optional profile-specific report fields for a specialized session."""
        return {}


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
