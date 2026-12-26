# DeAI Audio comparisons

For an offline preview, run `python3 scripts/clean_analog_master.py --input mix.wav --stems-dir "mix Stems" --mode preview --fidelity 84 --compare-with 73` from this folder. Open `Listen.html` beside the WAVs. Switch to `--mode full` to render both complete songs. Choose `--compare-with rap` to include Rap Focus. The numbered comparison tool below remains available for historical treatments.

For [Smart Preset Shootout](./SKILL.md#smart-preset-shootout-and-preview-checks), replace the mode, fidelity and comparison flags with `--shootout`. Compare all three presets blind in `Listen.html`. Try the playback simulations and render the chosen preset with `--mode full --fidelity 73 --check-preview "deai_out/mix-Shootout"` for Clean Blend, or substitute `84` or `rap`. Keep the original inputs and BPM.

For focused comparisons, replace `--mode preview` with `--preview-all` or `--preview-focus vocals`. Use **Blind A/B** on the listening page to compare takes without labels. Add `--difference` for separate monitoring WAVs. See [project recovery and inspection](./SKILL.md#focused-previews-recovery-and-inspection) for saving a session and checking individual parts.

**Vocal Dance defaults to 84 with High Frequency Detail off in v2.17.0.** Select 73 for the same three-band blend without the final drum adjustment. All 43 numbered treatments remain available.

For Rap Focus, use the main command with `--profile hiphop --fidelity rap`. The numbered comparison command only covers Vocal Dance.

This local runner targets the original mix's integrated loudness when the peaks allow it. It keeps global varispeed at 0% and sets the room return to 16% of the dry signal's RMS before summing. The engine still applies small stereo-linked timing changes.

If you only have the stereo mix, use the [beta splitter](./SKILL.md#stereo-stem-splitter-beta) once and pass its four-WAV `stems` directory to every take. Keep the alternate backing separate.

## Run a comparison

Use Python 3.10 or later with the project's NumPy, SciPy and SoundFile dependencies. Install FFmpeg with the `ebur128` and `ametadata` filters and make sure `ffmpeg` is on your path.

```bash
deai-master-compare \
  --input /path/to/mix.wav \
  --stems-dir /path/to/stems \
  --out-dir out/comparisons \
  --bpm 128
```

This writes `84.wav` and `84.json`. Add `--versions 73` for the alternative or `--versions 73 84` to hear both and see the error table. For short A/Bs, use the main mastering script with `--fidelity 84 --mode audition` or `--fidelity 73 --mode audition`. The main script processes the entire song before extracting the pairs.

With the downloaded skill, run `python3 scripts/compare_vocal_dance.py` from its directory with the same arguments. From a repository checkout, `python -m experiments.v290` also works. These commands render whole tracks. The standard mastering command handles short A/B auditions.

Supply a stereo 44.1, 48 or 96 kHz WAV at least two seconds long. Put matching stems in a separate folder or ZIP. [Smart Import](./SKILL.md#smart-import) converts temporary copies to 48 kHz and checks timing. Listen for any drift across the song.

```bash
python3 scripts/compare_vocal_dance.py --input mix.wav --stems-zip "mix Stems.zip" --versions 73 84 --preflight
```

Use `--stem-role "01.wav=lead"` for an ambiguous label and repeat for other parts as needed. Review any corrections, then repeat the command without `--preflight` and include the actual `--bpm` and a new `--out-dir`. Use `--auto-align` to apply checked corrections on temporary copies.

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
| 42 | Start from 38. Match the original's local mid and side energy in eight bands. Restore the attack of the drums while protecting overlapping vocal consonants. |
| 44 | Start from 42. Follow the original bass envelope below 145 Hz, then correct the remaining level difference at drum crests with a short stereo gain envelope. |
| 49 | Before the room return, blend 88% of the time-aligned, loudness-matched mix with 12% of the processed direct signal. Apply the room, stereo, tone and drum stages from 38, 42 and 44. |
| 57 | Start from 49. Match the 1.4–5.8 kHz vocal presence band using the lead stem to guide the adjustment, then restore body and short peaks. |
| 58 | Start from 49. Match nine narrower bands from 320 Hz to 16.6 kHz, allowing slower adjustments in lower bands. |
| 59 | Apply a warm tilt to 57. Lift 70–340 Hz by 0.16 dB and 1.35–3.3 kHz by 0.095 dB. Ease 5.85–12.1 kHz by 0.18 dB and 12.1–21.7 kHz by 0.32 dB. Recheck the drum peaks and loudness. |
| 69 | Warm finish from 59 with a 12 ms opening fade and 24 ms closing fade by default. |
| 70 | Neutral finish from 57 with the same fades. |
| **73** (alternative) | Start from 70 and change the direct blend before the room return. Use 34% processed sound below 760 Hz, 5.5% from 760 Hz to 6.85 kHz and 16.5% above. This keeps the vocal range close to the original. |
| 74 | Use a lighter 6.5% processed share on the direct signal and the vocal adjustment from 57. Vary the warm EQ with brightness, reduce its effect on hits and consonants, and apply both edge fades. |
| 75 | Use the same adaptive warmth and fades as 74 with the 12% processed share from 57. |
| **84** (default) | Start from 73. Match the first 25 ms of drum hits by adjusting the signal below 705 Hz by at most 0.92 dB. Protect loud peaks, skip hits with too little bass and check peaks and loudness again. |

For a local comparison, use `--versions 69 70`. Both prints begin and end at zero. All samples between the two short fades are preserved from their respective parents. For seamless transitions or loops, compare 59 and 57 without these fades. These finishes keep 38's timing and room setting. Compare the sustained bass, the start of each kick and the clarity of the vocal. The lowest tonal error and the closest drum peaks can occur on different prints.

On a short clip, the fades alone can shift loudness by more than 0.05 LU. If needed, the runner tries shorter opening and closing fades in order (6/12 ms, 3/6 ms, then 1/2 ms), starting from the unfaded audio each time. The report records the chosen pair in `edge_fade_ms`. Version 84 inherits the fades from 73. Every export still has to pass the same loudness and peak checks.

To compare a uniform blend with a three-band blend, use `--versions 70 73`. Version 73 filters only the difference between the processed and aligned direct signals. Both channels use the same centered filters. The three shares describe the passbands, with smooth transitions at the crossover frequencies. They do not change the room send. The JSON report lists the two crossover frequencies and the three shares from low to high.

To check drum definition, use `--versions 73 84`. Both use the same three-band blend, room level and short fades. Requesting both prints adds a side-by-side table in the terminal. It shows counts for peaks and attacks, the three 90th-percentile drum errors, and the mean absolute tonal error. The table shows `n/a` when a measurement is unavailable. Listen for the weight of the kick behind the vocal and compare the peak and 25 ms measurements below. The 0.92 dB limit applies to the bass correction itself, before the subsequent peak and loudness adjustments.

The runner rebuilds prerequisite versions in memory, including intermediate 24-bit rounding. You can request one version directly. Long tracks and large stem sets can require several GB of RAM. Timing experiments stop if they exceed 20 ms of displacement or 3.5 cents of local rate change.

## Check the exports

Each successful version writes a full-length stereo PCM 24-bit WAV and a JSON report, such as `19.wav` and `19.json`. Use a new output directory for repeat runs. Existing outputs are protected. If a later comparison fails, earlier completed files remain.

If an intermediate peak is too loud, the runner retries once with the same gain reduction on the mix and all stems. It restores as much level as possible with a −1.1 dBTP ceiling. A high final peak can also trigger a constant stereo gain reduction. No limiter is added. For a protected render, compare `source_lufs` with `target_lufs` and check `metrics.headroom.gain_db` for the net change. The offline player matches playback levels when a take is reduced.

The runner rejects clipped prints, true peaks over −1 dBTP in either FFmpeg or the 8× check, and loudness differences over 0.05 LU from the effective target. Reports include the file SHA-256, loudness, true peak, timing, tonal and width changes, and event-based errors against the original mix. Missing event measurements appear as `null`. Use these measurements alongside listening tests. The runner makes no network requests or predictions about third-party scores.

Compare `drum90` with `rms25_p90` and `crest25_p90`. The first measures peak differences around up to 200 strong hits. The other two measure RMS level and crest factor differences over the first 25 ms of all drum attacks above −38 dBFS in the reference mix, excluding the first and last 100 ms. Each value is a 90th-percentile absolute error in dB. A matched peak can hide a change in the body of the hit. See `active_hits_25ms` for the sample count. If 84 increases the 25 ms errors or the kick sounds less distinct, keep 73 for that track.

From a source checkout, run the tests with `python -m unittest discover -s tests` and `python tests/test_regression.py`.

## High Frequency Detail

This optional finish follows the existing Drum Match preset. **Off** preserves its original sound. **Adaptive** chooses between Off, Natural Highs and Vocal Air. It looks at the prominence of the lead in active passages, vocal and drum attacks per minute, the existing treble level and how quickly the top end falls away. These are listening suggestions. They do not predict a detector rating.

| Option | When to try it |
|---|---|
| Off | The top end already sounds clear or you want the previous sound. |
| Adaptive | Start here for a recommendation based on the recording. |
| Natural Highs | Dense drums and instruments lose definition in the top octave. It includes percussion harmonics and eases persistent high resonances. |
| Vocal Air | The lead alternates with instrumental passages. It reduces the return as the lead comes forward to protect consonants. |

Both detail finishes blend the dry mix across sections, match drum decay to the interval before the next hit, and generate overtones from the music itself. They protect consonants and drum peaks, check mid and side power, and reduce the harmonic contribution if level or balance moves too far. The reported strength is the share of the optional harmonic treatment after those checks. It excludes the adaptive drum and room work. Natural Highs evaluates two room mixes and usually takes longer.

Drum Match keeps a 16% wet-to-direct RMS ratio at summing, zero global varispeed, the imported frame count and 48 kHz stereo 24-bit WAV output. Local timing changes remain stereo-linked. No new limiter is applied. Clean Blend and Rap Focus retain their own settings. Compare a chorus, a sparse verse and the drum tails at equal playback level.

Use the full distribution with its companion modules and FFmpeg. The default is `--detail off`. For a manual override, use `--fidelity 84 --detail natural-highs` or `--fidelity 84 --detail vocal-air`. A request for extra detail requires aligned stereo stems, one lead and one drum stem and the stock Drum Match processing settings. Explicit incompatible choices stop with a message. Adaptive can leave detail off. The independent classic workflow remains available with detail off.

```sh
deai-master --input "mix.wav" --stems-dir "mix Stems" --recommend-only
deai-master --input "mix.wav" --stems-dir "mix Stems" --fidelity smart --detail adaptive --mode audition --out-dir "Listening"
deai-master --input "mix.wav" --stems-dir "mix Stems" --fidelity smart --detail adaptive --mode full --out-dir "Exports"
```

The recommendation explains the choice. The full report records the requested and applied setting, the final strength and any automatic reduction. A nonzero detail setting with the default auto profile enables smart preset selection. Setting an explicit tempo overrides the estimate.
