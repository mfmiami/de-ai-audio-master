"""Render v2.16.0 Vocal Dance comparisons as full-length 24-bit WAVs and JSON reports."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import soundfile as sf

from . import smart_import
from .render import DEFAULT_VERSION, Session, VERSIONS, output_paths


def _print_comparison(results):
    """Let listeners weigh peak, attack and tone differences on this mix."""
    if not {73, 84}.issubset(results):
        return

    def db(value):
        return "n/a" if value is None else f"{value:.3f}"

    print("Absolute errors vs. the mix in dB (lower is closer)")
    print("Version  Peaks  Peak P90  Attacks  25 ms RMS P90  25 ms crest P90  Tone mean")
    for k in (73, 84):
        row = results[k]
        print(f"{k:7d}  {row['hits']:5d}  {db(row['drum90']):>8}  "
              f"{row['active_hits_25ms']:7d}  {db(row['rms25_p90']):>13}  "
              f"{db(row['crest25_p90']):>15}  {db(row['tone']):>9}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="%(prog)s 2.16.0")
    parser.add_argument("--input", type=Path, required=True, help="44.1, 48 or 96 kHz stereo source WAV")
    smart_import.add_options(parser, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--bpm", type=float, help="Track tempo (30–240 BPM)")
    parser.add_argument("--versions", type=int, nargs="+", choices=VERSIONS, default=[DEFAULT_VERSION],
                        metavar="ID", help="Default 84 (three-band blend with drum correction). "
                        "Choose 73 for the blend alone. Also accepts 07, 11–40, 42, 44, 49, "
                        "57–59, 69, 70, 74 and 75.")
    parser.add_argument("--backbeat-start", type=float, default=0.,
                        help="Earliest time in seconds for version 40's alternating beats")
    args = parser.parse_args()
    args.stems_dir = args.stems_zip or args.stems_dir
    if not args.preflight:
        if args.bpm is None or args.out_dir is None:
            parser.error("Provide --bpm and --out-dir to render comparisons")
        if not shutil.which("ffmpeg"):
            parser.error("FFmpeg is required for EBU R128 loudness matching")
    try:
        with smart_import.prepare(args) as (source, folder, report):
            if args.preflight:
                print(json.dumps(report, indent=2, allow_nan=False))
                return
            args.input, args.stems_dir = Path(source), Path(folder)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            if args.out_dir.resolve() == args.stems_dir.resolve():
                parser.error("Keep the output directory separate from the stems")
            versions = list(dict.fromkeys(args.versions))
            for k in versions:
                for path in output_paths(args.out_dir, k):
                    if path.exists() or path.is_symlink():
                        parser.error(f"Output already exists: {path}")
            session = Session(args.input, args.stems_dir, args.bpm, args.backbeat_start)
            results = {}
            for k in versions:
                stats = session.export(k, args.out_dir)
                results[k] = stats
                print(f"{k:02d}.wav  {stats['lufs']:.3f} LUFS  {stats['peak8']:.2f} dBTP (8x)")
            _print_comparison(results)
    except (ValueError, OSError, sf.SoundFileError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
