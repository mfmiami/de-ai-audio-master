"""Render v2.9.0 Vocal Dance comparisons as full-length 24-bit WAVs and JSON reports."""
import argparse
from pathlib import Path
import shutil
import subprocess

import soundfile as sf

from .render import Session, VERSIONS, output_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="%(prog)s 2.9.0")
    parser.add_argument("--input", type=Path, required=True, help="48 kHz stereo source WAV")
    parser.add_argument("--stems-dir", type=Path, required=True, help="Aligned stereo WAV stems")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bpm", type=float, required=True, help="Track tempo (30–240 BPM)")
    parser.add_argument("--versions", type=int, nargs="+", choices=VERSIONS, required=True,
                        metavar="ID", help="One or more comparisons, 07, 11–40, 42, 44, 49, 57–59, 69, 70, 73–75 or 84")
    parser.add_argument("--backbeat-start", type=float, default=0.,
                        help="Earliest time in seconds for version 40's alternating beats")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg is required for EBU R128 loudness matching")
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if args.out_dir.resolve() == args.stems_dir.resolve():
            parser.error("Keep the output directory separate from the stems")
        versions = list(dict.fromkeys(args.versions))
        for k in versions:
            for path in output_paths(args.out_dir, k):
                if path.exists() or path.is_symlink():
                    parser.error(f"Output already exists: {path}")
        session = Session(args.input, args.stems_dir, args.bpm, args.backbeat_start)
        for k in versions:
            stats = session.export(k, args.out_dir)
            print(f"{k:02d}.wav  {stats['lufs']:.3f} LUFS  {stats['peak8']:.2f} dBTP (8x)")
    except (ValueError, OSError, sf.SoundFileError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
