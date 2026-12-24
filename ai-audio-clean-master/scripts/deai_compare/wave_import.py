"""Stereo WAV import for the CLI. Files in the user's library are read-only."""
from functools import lru_cache
from pathlib import PureWindowsPath
import os
import re
import shutil
import stat
import zipfile
import zlib

import numpy as np
from scipy import signal
import soundfile as sf

from .common import SR

MAX_FILES = 64
MAX_EXPANDED = 3_000_000_000


def unpack(archive, destination):
    """Read bounded ordinary ZIPs. Never use a member path as a destination."""
    paths, seen, total = [], set(), 0
    destination.mkdir()
    try:
        with zipfile.ZipFile(archive) as z:
            entries = z.infolist()
            if len(entries) > 4096:
                raise ValueError("Too many entries in the stem ZIP.")
            for entry in entries:
                name = entry.orig_filename.replace("\\", "/")
                if not name.lower().endswith(".wav"):
                    continue
                parts = name.split("/")
                if (PureWindowsPath(name).drive or any(p in ("", ".", "..") for p in parts)
                        or re.search(r'[:\x00-\x1f]', name)
                        or stat.S_ISLNK(entry.external_attr >> 16)):
                    raise ValueError("Unsafe WAV path in the stem ZIP.")
                if any(p.startswith(".") or p == "__MACOSX" for p in parts):
                    continue
                leaf = parts[-1]
                reserved = (os.path.isreserved(leaf) if hasattr(os.path, "isreserved")
                            else re.fullmatch(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])\..*", leaf, re.I))
                if reserved or leaf.casefold() in seen:
                    raise ValueError(f"Duplicate or reserved stem filename: {leaf}")
                seen.add(leaf.casefold())
                total += entry.file_size
                if (len(seen) > MAX_FILES or total > MAX_EXPANDED
                        or not 0 < entry.file_size <= 500_000_000):
                    raise ValueError("Use up to 64 WAVs and 3 GB of expanded audio per ZIP.")
                if entry.flag_bits & 1 or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    raise ValueError("Choose an unencrypted ZIP with stored or deflated WAVs.")
                path = destination / leaf
                with z.open(entry) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                    if dst.tell() != entry.file_size:
                        raise ValueError(f"Incomplete ZIP member: {leaf}")
                paths.append(path)
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError) as exc:
        raise ValueError("Incomplete, damaged or unsupported stem ZIP.") from exc
    if not paths:
        raise ValueError("No WAV stems found in the ZIP.")
    return sorted(paths)


def inspect(path):
    info = sf.info(path)
    if (info.channels != 2 or info.format not in ("WAV", "WAVEX")
            or info.subtype not in ("PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE")
            or info.samplerate not in (44100, SR, 96000) or info.frames <= 0):
        raise ValueError(f"{path.name} needs to be a stereo 44.1, 48 or 96 kHz PCM or float WAV.")
    return info


@lru_cache(maxsize=2)
def _filter(rate):
    """The web importer's normalized Blackman-Harris sinc, in upfirdn order."""
    up, down, radius, hz = (160, 147, 112, 21000) if rate == 44100 else (1, 2, 160, 22000)
    offsets = np.arange(-radius * up, radius * up + 1) / up
    cutoff = 2 * hz / rate
    h = cutoff * np.sinc(cutoff * offsets) * signal.windows.blackmanharris(len(offsets))
    h[-1] = 0  # Exactly 2*radius coefficients per phase, including phase zero.
    phases = np.arange(len(h)) % up
    h /= np.bincount(phases, weights=h)[phases]
    return up, down, radius, h / up


def convert(source, dest, info):
    """Keep the native path intact. Use overlap from real samples at chunk boundaries."""
    if info.samplerate == SR:
        return source
    up, down, radius, h = _filter(info.samplerate)
    frames = (info.frames * up + down // 2) // down
    chunk = 5 * info.samplerate
    margin = ((radius + down - 1) // down) * down
    with sf.SoundFile(source) as f, sf.SoundFile(dest, "x", samplerate=SR, channels=2,
                                                  format="WAV", subtype="FLOAT") as out:
        for first in range(0, info.frames, chunk):
            start = max(0, first - margin)
            stop = min(first + chunk, info.frames)
            f.seek(start)
            x = f.read(min(info.frames, stop + margin) - start)
            if not np.isfinite(x).all() or np.max(np.abs(x)) > 16:
                raise ValueError(f"Invalid audio in {source.name}")
            y = signal.resample_poly(x, up, down, axis=0, window=h)
            offset = (first - start) * up // down
            count = min(frames - out.tell(), chunk * up // down)
            out.write(y[offset:offset + count])
        if out.tell() != frames:
            raise ValueError("Rate conversion did not preserve the expected duration.")
    return dest


def correct(source, dest, lag, frames):
    """Shift both channels by whole frames, preserving the stored sample format."""
    with sf.SoundFile(source) as f:
        head, pad = max(lag, 0), max(-lag, 0)
        count = min(len(f) - head, frames - pad)
        if (abs(lag) > SR // 4 or abs(len(f) - frames) > 2 * SR or count <= 0):
            raise ValueError(f"{source.name} needs manual alignment.")
        for start, size in ((0, head), (head + count, len(f) - head - count)):
            f.seek(start)
            if size and np.any(f.read(size) != 0):
                raise ValueError(f"A timing correction would cut audio from {source.name}. "
                                 "Check the original export.")
        f.seek(head)
        with sf.SoundFile(dest, "x", samplerate=SR, channels=2,
                          format="WAV", subtype=f.subtype) as out:
            out.write(np.zeros((pad, 2)))
            for block in f.blocks(blocksize=SR, frames=count):
                out.write(block)
            out.write(np.zeros((frames - pad - count, 2)))
            if out.tell() != frames:
                raise ValueError("Incomplete aligned stem.")
