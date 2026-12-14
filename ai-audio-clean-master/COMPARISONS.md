# Vocal Dance comparisons for v2.9.0

Use this local runner to compare numbered treatments at the original mix's integrated loudness. It keeps global varispeed at 0% and sets the room return to 16% of the dry signal's RMS before summing. The engine still applies small stereo-linked timing changes.

## Run a comparison

Use Python 3.10 or later with the project's NumPy, SciPy and SoundFile dependencies. Install FFmpeg with the `ebur128` and `ametadata` filters and make sure `ffmpeg` is on your path.

```bash
deai-master-compare \
  --input /path/to/mix.wav \
  --stems-dir /path/to/stems \
  --out-dir out/v290 \
  --bpm 128 --versions 7 19 34 38
```

With the downloaded skill, run `python3 scripts/compare_vocal_dance.py` from its directory with the same arguments. From a repository checkout, `python -m experiments.v290` also works. These commands render whole tracks. The standard mastering command handles short A/B auditions.

Supply a 48 kHz stereo WAV at least two seconds long, with a frame count divisible by 960 (20 ms). Put only the matching, time-aligned stereo stems in the stems directory. Each `.wav` must have the same rate and frame count as the mix. The runner checks dimensions. Listen for timing offsets yourself.

Use descriptive filenames with exactly one lead vocal and one drum stem, such as `Lead Vocals.wav` and `Drums.wav`. Versions 27 and 28 also need keys, synth and guitar. Version 29 needs bass and 30 needs percussion. Version 31 requires all those roles. Pass the actual track tempo in BPM. For 40, use `--backbeat-start` to specify an optional start time in seconds.

## Choose a comparison

| Version | Treatment |
| --- | --- |
| 07 | Individual stem processing, section tonal matching, source-aware treble, room return and attack protection. Bypasses the final mix bus limiter. |
| 11–14 | Isolate width correction, parallel compression and dynamics recovery, then combine them. |
| 15–19 | Vary the compression blend and protection for overlapping drum hits and vocal consonants. Version 19 uses a 22.5% parallel blend. |
| 20–27 | Match local levels, voice and drum attacks to the original. Compare small timing changes and, starting at 25, stereo width correction. |
| 28–32 | Add quiet harmonic returns from melodic stems, bass or percussion. Version 31 combines them and 32 omits the returns. |
| 33–34 | Control stereo spread at attacks. Version 34 also adjusts width in the 1–4 and 10–16 kHz bands. |
| 35–38 | Reduce room energy around consonants, narrow the room sides or duck the return under vocals. Version 38 combines these with width and dynamics corrections. |
| 39–40 | Start from 34 and adjust timing within 32-beat phrases or alternating beat pairs. Both require a stable kick grid and complete beat groups. |

The runner rebuilds prerequisite versions in memory, including intermediate 24-bit rounding. You can request one version directly. Long tracks and large stem sets can require several GB of RAM. Timing experiments stop if they exceed 20 ms of displacement or 3.5 cents of local rate change.

## Check the exports

Each successful version writes a full-length stereo PCM 24-bit WAV and a JSON report, such as `19.wav` and `19.json`. Use a new output directory for repeat runs. Existing outputs are protected. If a later comparison fails, earlier completed files remain.

The runner rejects clipped prints, true peaks over −1 dBTP in either FFmpeg or the 8× check, and loudness differences over 0.05 LU. A loud source may leave insufficient headroom. Reports include the file SHA-256, loudness, true peak, timing, tonal and width changes, and event-based errors against the original mix. Missing event measurements appear as `null`. Use these measurements alongside listening tests. The runner makes no network requests or predictions about third-party scores.

From a source checkout, run the tests with `python -m unittest discover -s tests` and `python tests/test_regression.py`.
