---
name: ai-audio-clean-master
description: >-
  Clean and master local WAV mixes, split a stereo WAV into stems (beta) and use aligned stems. Use for audio cleanup,
  Smart Import, ZIP stem checks, Smart Preview, blind A/B, Smart Preset Shootout, playback simulation, preview-to-final checks,
  stem inspection, local project recovery, quality reports, Rap Focus
  for rap and hip-hop, Vocal Dance comparisons and verified 24-bit WAV exports.
metadata:
  version: "2.17.0"
  short-description: Local WAV cleanup, blind shootouts and verified 24-bit exports
---

# DeAI Audio (`ai-audio-clean-master`)

Preserve the source mix, stereo image and dynamics. Compare the processed audio
with the original at matched loudness and report audible limitations.

## Non-Negotiable Rules

1. **Audition first.** If you cannot access or directly listen to the audio, stop and tell the user before processing anything.
2. **Never use watery spectral resynthesis or cheap MIDI swaps.** Do not use General MIDI / FluidSynth presets, STFT sinusoidal peak-tracking (`SMS`), broadband random-phase resynthesis, or STFT octave bin-copying above the HF cliff, because these create watery "MP3 birdie" or metallic artifacts on exposed sections.
3. **Preserve stereo coherence and dynamics.** Never apply independent-channel time-warping (causes L/R phase drift/flanging), raw early-reflection room slap, chunked crossfade seams, or brickwall loudness slamming.
4. **Stay honest about third-party detectors.** Never claim a SubmitHub or other external AI-detector score unless the user actually tests the exported file and reports the result. Report any local metrics separately.

## Smart Import

Use the full script from the skill folder. For a single song, add `--preflight` to the intended command to check inputs without rendering, splitting or downloading models. Review `ready`, `issues`, `stems`, `corrections` and `estimate`. Use `--recommend-only` separately for preset and tempo analysis.

```bash
python3 scripts/clean_analog_master.py --input "Song.wav" --stems-zip "Song Stems.zip" \
  --stem-role "01.wav=lead" --stem-role "02.wav=drums" --mode preview --fidelity 84 --preflight
```

- Keep the mix outside the ZIP or stem folder. For stock presets and splitting, accept stereo 44.1, 48 or 96 kHz PCM or float WAVs. Mixed rates are fine. Temporary conversion preserves duration to the nearest 48 kHz frame. Use the imported frame count for export checks and report any conversion. Classic uses the native rate.
- Use `--stems-dir` for an existing folder or `--stems-zip` for a ZIP of matching stems. Confirm one lead and one drum stem. Override ambiguous roles by exact basename when the part is known. Options are `lead`, `backing`, `drums`, `bass`, `percussion`, `guitar`, `keys`, `strings`, `brass`, `synth` and `other`. Do not include both Other exports.
- Review proposed shifts against the original. Positive `shift_earlier_frames` advances the stem, negative delays it. Positive `end_pad_frames` adds silence, negative trims it. With confirmed matching takes, use `--auto-align` for verified constant shifts up to 250 ms and length differences up to two seconds. Never trim audible material or change the source. If alignment fails or drifts, identify the affected files and request matched exports.
- Omit `--preflight` to run. Repeat the same role overrides and timing choices for analysis, preview and full export. Check `smart_import` in the report and describe any applied fixes. CPU time and working RAM are estimates that exclude import, model downloads and retries. For a lighter run, try a preview or Quick split.

## Stereo stem splitter (beta)

Prefer original stems. When the user requests separation or wants a stem-based finish from a mix alone, use the full skill with Node.js 22+ on the path. Classic stereo cleanup can still run without the splitter. Accept one 44.1, 48 or 96 kHz stereo PCM or float WAV from 2 to 320 seconds, up to 240 MB at 48 kHz. Preserve the imported frame count even if the final 20 ms block is short. Do not pad or trim the source.

```bash
python3 scripts/clean_analog_master.py --input "mix.wav" --split-only --out-dir out
python3 scripts/clean_analog_master.py --input "mix.wav" --stems-dir "out/mix-Split-Detailed/stems" --mode preview --fidelity smart --out-dir out
```

- Detailed is the default when splitting (about 197 MB). Use `--split-stems quick` for the lighter pass (about 79 MB). Only model files download from deaiaudio.app, are verified and cached in `~/.cache/deai-audio/spleeter-v1.4.0`. For a strictly offline request use `--offline`. Set `--models-dir` for a custom cache. No audio leaves the machine.
- Use the actual `stems_dir` returned by the first command. Repeated runs get distinct folders. The four 24-bit stems are Vocals, Drums, Bass and Other. Clean reduces bleed when available. Request `--split-other full` for the reconstructing set. Keep the alternate outside the cleanup set.
- To separate and process in one pass use `--split-stems detailed` in place of `--stems-dir`. With Auto profile and fidelity, this selects Smart. Use FFmpeg for preview and stock finishes. Respect the audition workflow and use matched timing checks as for original stems.
- Report generated stems as estimates. Review `split.json` for the selected backing, gain and Full reconstruction error. Check isolation, vocal bleed and soft transients by ear. A good sum alone does not measure separation quality.

## Smart Preview and listening sessions

Use the complete installed script with FFmpeg and a supported stereo mix plus aligned stems. For a quick comparison use the following command from the skill folder.

```sh
python3 ./scripts/clean_analog_master.py --input "Song.wav" --stems-dir "Song Stems" \
  --mode preview --fidelity 84 --compare-with 73 --out-dir "Listening"
```

- Choose 20, 24 (default) or 30 seconds with `--preview-seconds`. Use `--preview-start` in seconds for a requested passage. Otherwise the selection follows mix, vocal and drum activity. Check source alignment and the suggested BPM first. A preview uses short context and can differ from the full song.
- Listening sessions use smart selection if both profile and fidelity are Auto. With Auto fidelity, the Vocal Dance profile uses 84 and the Hip-Hop profile uses Rap Focus. Omitting the mode with a listening option makes a preview except for `--check-preview`, which implies full mode.
- For A choose `--fidelity 84` (Drum Match), `73` (Clean Blend), `rap` (Rap Focus) or `smart`. For B use `--compare-with 84`, `73`, `rap`, `adaptive`, `natural-highs` or `vocal-air`. The last three apply to Drum Match. Keep detail off unless requested. If the choices resolve identically, explain why and select a distinct requested alternative.
- Use `--mode full` explicitly for final outputs. Keep both settings for a requested pair or promote the preferred take to A. For example, if B was Vocal Air, render with `--fidelity 84 --detail vocal-air --mode full --dashboard`. Keep the same tempo and stems. A single full render needs `--dashboard` or `--check-preview` to include the player. Classic profiles use the existing audition or full modes.
- Return the exact paths to `Listen.html`, `session.json` and the selected WAVs. Keep the listening folder together locally. It contains a copy of the reference passage or song. Listen to the highlighted changes in drum impact, vocal detail, tonal balance and stereo width. Switch with 1/2/3 or X and toggle the loop with L.
- Report the actual source range. Add `start_frame / sample_rate` to each relative marker time in `takes[].metrics.quality.highlights`. The dashboard reports absolute changes at the 90th percentile. Highlight values are signed. Interpret them as listening cues. Check the full export before drawing conclusions.

## Smart Preset Shootout and preview checks

- For a three-preset comparison, use `--shootout --preflight` with one mix and its matching stems. Then use `--shootout --save-project "Song-project.json" --out-dir "Listening"` with the same inputs and a new project name. Choose up to three focuses automatically, or use one `--preview-focus` or `--preview-start`. Each passage gets Drum Match (84), Clean Blend (73) and Rap Focus (rap) at the same BPM, zero global varispeed and detail off. Omit profile, fidelity, detail, pair and difference options for this step.
- Return the actual shootout `Listen.html` path. Ask the listener to compare all three samples at matched loudness with 1, 2 and 3, then vote or choose No preference. The player shuffles each passage and reveals the preset names at the end. Votes are local to the tab. Never invent votes or treat the tie-break measurements as a listening preference. Use the listener’s chosen preset for the full render.
- Playback modes are Studio, Smartphone, Car, Small speakers, Mono and Low volume. They affect monitoring only. If prompted, select the listening folder or its WAVs together in the browser. Use Studio to hear unfiltered stereo.
- For a verified export, use the chosen preset, original BPM and exactly the same prepared stems. For example, run `--project "Song-project.json" --mode full --fidelity 73 --check-preview "Listening/Song-Shootout" --out-dir "Final"`. Check the pairing with `--preflight` first. Use the actual preview directory or its `session.json`. Single and focused CLI v2.17.0 previews also work. For earlier sessions, recreate matching previews before requesting a check. Preserve all previous renders.
- Return the full 24-bit WAV and paths to `Listen.html`, `Review/Check.html` and `session.json`. Keep the short `Review/` copies separate from deliverables. Read `preview_check.comparisons`. Report final minus preview loudness and level-matched changes in drum impact, vocal detail and stereo width. Review changes of 0.5 LU, 1 dB, 1 dB and 1.5 dB respectively. Report limited readings as unavailable. Use `cues[].song_seconds` without adding the offset again. The checks guide listening and never adjust the export.

## Focused previews, recovery and inspection

- Use `--preview-focus vocals`, `energy` or `dynamics` to check one type of passage. For up to three passages use `--preview-all` and return the top-level `Listen.html` index. Use `--preflight` to check the planned ranges first. Never combine a focus with a manual start. Report a suggested fallback when the song has too little suitable material.
- Read each take’s `listening_guide`. For a cue use `song_seconds` directly. Explain what to listen for and flag insufficient evidence or unsafe peaks. A closer measurement does not establish a preference. For a blind comparison, ask the listener to open **Blind A/B** and choose one, three or five rounds. Only report votes the listener provides.
- For a request to hear what changed, add `--difference`. This writes an attenuated, loudness-matched difference WAV per take. Keep these listening files separate from deliverables. Timing differences can leave music audible.
- For a reusable project, add `--save-project "Song.json"` to the single-song render. Use a new filename. Keep the mix, matching folder or ZIP and any generated stems. Run `--project "Song.json" --preflight` before reopening. Relink moved files with `--input` and `--stems-dir` or `--stems-zip`. If the checksums change, start a new project. Use `--mode full` to promote a preview to a full render.
- Use `--save-preset` and `--preset` for settings across songs. Recheck BPM. CLI projects and presets are local JSON recipes without embedded audio. They are separate from browser projects. Keep source references private.
- For isolated listening, use `--inspect-stems` with one mix and its stems as a separate step. Return the paths to `Inspect.html` and `inspection.json`. Check solo, mute, stereo, mono, levels, timing and the stem sum. Allow about 0.51 MB per second per stereo track, including the mix. The adjacent `monitor` folder contains audio copies. Keep it private and attached to the page.

## Smart recommendations and High Frequency Detail

Use `--recommend-only` with a single mix and its matching stems to inspect the suggested preset, tempo and supporting measurements. Review ambiguous half-time counts with the user or use a known BPM. For a requested smart render, use the auto profile with `--fidelity smart`. This can recommend Drum Match, Clean Blend or Rap Focus. Respect an explicit finish or tempo. A stem may have one extra silent frame at the end.

High Frequency Detail defaults to Off, including when smart preset selection suggests a treatment. Enable Adaptive only on request. Use `--fidelity smart --detail adaptive` when requested. Review the recommendation and its reason before rendering. Use `--fidelity 84 --detail vocal-air` or `--fidelity 84 --detail natural-highs` for a manual Drum Match override. Use the same choice for the audition and full export. Check the applied strength and any safety reduction in the final report. Clean Blend and Rap Focus keep their existing sound. Never infer a detector score from the recommendation.

## Rap Focus for rap and hip-hop

When the user requests Rap Focus, use `--profile hiphop --fidelity rap` in the main script for both audition and full export. Selecting hip-hop alone keeps the classic profile and its +1.10% speed setting. The default auto mode keeps the previous routing. Smart preset selection can recommend Rap Focus.

Use FFmpeg and matching stereo WAVs at least two seconds long with equal frame counts after import. Keep the mix outside the stem folder. Include exactly one lead vocal stem and one drum stem. Check the stem sum against the mix near the start, middle and end. If the inputs are incompatible, explain the problem before changing any settings.

```bash
python3 ./scripts/clean_analog_master.py --input "Song.wav" --stems-dir "Song Stems" \
  --profile hiphop --fidelity rap --mode audition --out-dir "out/rap"
```

The finish processes vocals, drums, bass and instruments separately. The additional room return starts at 14.8% of reference RMS before edge fades and excludes the bass. Leave legacy room presets off, both processing stages on and the default seed in place. Rap Focus uses 8× oversampling, 0% global varispeed, stereo-linked microtiming and no final limiter. The BPM estimate only affects the report. Listen for the vocal center, kick definition and upper treble in stereo and mono.

## Choose the Vocal Dance finish

Use **84 by default** for Vocal Dance with compatible stems. Use **73** when requested or when the extra drum correction makes the kick less distinct. Both preserve the original frame count with 0% global varispeed and a 16% room return. They include individual stem treatment, transient protection, section tonal matching and source-aware treble. They use the same three-band blend and no final limiter. Only 84 makes the additional low-frequency adjustment during the first 25 ms of drum attacks.

- For a known Vocal Dance song, pass `--profile vocal-dance`. When the user asks for 84, 73 or the new Vocal Dance default, use `--fidelity 84` or `--fidelity 73` explicitly so genre detection cannot change the requested finish. Keep these settings identical in the audition and master. Use the full installed folder with its companion modules.
- Verify FFmpeg, one lead vocal and one drum stem, and aligned stereo WAVs at least two seconds long with matching frame counts after import. Check the actual BPM. Use `--bpm` when known. The main script can estimate it. Check both the start and end for drift. Do not trim or resample the source to force eligibility.
- In automatic mode other profiles keep their usual processing. Unsupported material or manual processing options can select the classic path. Confirm `fidelity`, `profile` and `varispeed_pct` in the result. If a requested numbered treatment cannot run, explain the specific incompatibility. A failed quality check stops that export.
- For the previous workflow, existing room presets, a custom combination of stages or ablation, use `--fidelity classic`. An explicit room preset is a separate choice from 84 and 73. Classic Vocal Dance uses +1.25% global varispeed unless overridden, so specify `--varispeed-pct 0` for original duration. Stereo-linked microtiming can remain at 0% global varispeed.

## Workflow

### Step 1: Gather Inputs & Verify Environment
Collect from the user (or infer from the workspace):
- Original stereo mix WAV (`--input`, or a folder of WAVs for batch mode)
- Optional stems directory (`--stems-dir`)
- Genre profile (`--profile auto` by default, which inspects fullband and `2-16 kHz` stem energy, or falls back to a stereo-only spectral/transient classifier when no stems are present, to pick `electronic`, `vocal-dance`, `rock`, `hiphop`, or `acoustic`; or pass any profile explicitly)
- Classic `--varispeed-pct` (defaults to `0.0` for `electronic` and `acoustic`, `+1.25` for `vocal-dance`, `+1.15` for `rock`, and `+1.10` for `hiphop`; pass `--varispeed-pct 0` to keep the original global speed and duration)
- For Classic Vocal Dance, `--section-tonal-matching` enables power-normalized local stereo-linked tonal matching on a 6-second grid. The independent experimental `--source-aware-treble` option weights spectral flatness by each channel's energy in the 5.5–10 kHz band so silent channels do not suppress restoration. It uses activity gating and an equal-power blend above 11.2 kHz. Both options default to off and can be combined in audition or full mode.
- With aligned Classic Vocal Dance WAV stems, use `--individual-stems` for role-specific processing and add `--transient-protection` to protect attacks. Both default to off. Verify matching sample rates, frame counts and musical alignment.
- For a classic room preset, select `--room-preset reference` (53), `--room-preset balanced` (56) or `--room-preset refined` (58). Reference separates the vocal and instrument rooms. Balanced also trims excess 4–10 kHz side energy in the room return. Refined adds softer early instrumental reflections and 44 ms of vocal pre-delay. The default is `off`.
- Room presets need a Vocal Dance mix, active non-bass stems and a sample rate of at least 32 kHz. They set 0% varispeed and enable both matching options, individual stem processing and transient protection. Leave the stem and mix passes enabled. The 16% refers to the wet-to-dry RMS ratio before summing. Use the same preset for audition and export. Check the vocal consonants, drums, room decay and mono image on the final render. Report the preset and measured results for that file only.
- Optional `--no-limiter` flag to bypass mix-bus compression and the final 8x peak-safety ceiling (ideal when you want untouched peak dynamics or plan to apply your own mastering limiter in a DAW)
- Optional `--mp3` flag in `full` mode to also encode a metadata-free 320 kbps MP3 alongside the 24-bit WAV (requires `ffmpeg`)
- Optional audition ranges (`--audition-ranges auto` by default, which picks an exposed opening, strongest hook, and densest chorus; or pass explicit ranges like `32-46,110-122`)
- Whether to pause for A/B audition approval first (`--mode audition`, default) or render the full master directly (`--mode full`)

Verify Python with NumPy, SciPy and SoundFile is available. Standard WAV mastering can use its built-in meter when FFmpeg is unavailable. MP3 export, Rap Focus, finishes 84 and 73, and all numbered comparisons require FFmpeg.

### Optional full-length Vocal Dance comparisons

For full-length comparisons use [the comparison guide](./COMPARISONS.md) and [the companion script](./scripts/compare_vocal_dance.py). Omitting `--versions` renders 84 alone. Use `--versions 73` for the alternative or `--versions 73 84` to compare both. Listen to the kick under the vocal and compare `drum90`, `rms25_p90` and `crest25_p90`. Lower values indicate smaller differences from the original. Other numbered treatments are listed in the guide. Distinguish these comparison IDs from the older room preset numbers.

Check the mix and aligned stereo stems for identical frame counts after 48 kHz import, at least two seconds of audio and exactly one lead vocal and one drum stem. Verify musical alignment and BPM. Use the actual tempo and requested comparison numbers in a new output directory. Each treatment fixes global varispeed at 0% and the room return at 16% of dry RMS. Versions 39 and 40 require a stable kick grid.

```bash
python3 ./scripts/compare_vocal_dance.py --input "mix.wav" --stems-dir "mix Stems" \
  --bpm 128 --versions 73 84 --out-dir "out/comparisons"
```

Drum Match, Clean Blend, Rap Focus and numbered comparisons automatically retry once if an intermediate peak needs extra headroom. Keep the source and stem files untouched. If `metrics.headroom` is present, report the net gain change (`gain_db`), the original loudness and the adjusted target (`target_lufs`). The temporary working gain can be larger than the final reduction. A zero net adjustment means the original target was restored. When a take is reduced, `Listen.html` matches playback volume for comparison. Keep the protected WAV at its exported level.

Each successful treatment writes a full-length 24-bit WAV and matching JSON. Check the report and listen to the export. Report the measured loudness difference, both true peaks, clipping count, timing changes and relevant vocal and drum errors. Treat missing event measurements as unavailable. If a check fails, report the reason and retain any completed versions. No external checker runs as part of this command.

### Step 2: Run the Audition Pass First (Default)
Run [scripts/clean_analog_master.py](./scripts/clean_analog_master.py) with the selected settings. For Rap Focus, 84 and 73 the script processes the whole mix in memory, takes aligned excerpts and level-matches each pair. It saves only the audition WAV. This example uses the Vocal Dance default.

```bash
python3 ./scripts/clean_analog_master.py \
  --input "/path/to/original.wav" \
  --stems-dir "/path/to/stems" \
  --profile vocal-dance --fidelity 84 \
  --audition-ranges "auto" \
  --out-dir "/path/to/output" \
  --mode audition
```

For a stereo mix without stems, omit `--stems-dir` and `--fidelity 84`. Select the appropriate classic profile, or use `--profile auto` to classify the mix.

### Classic profiles and options
- **Profile `electronic`** (8x / 384 kHz oversampled synth-led Hi-Fi chain):
  - 87.5%-overlap exact additive 2-way Wiener stem split (`original == backing + target_stem`, error `~1e-15`) with correlated-bleed projection (`r > 0.35`), `1.4x` vocal guard, and sub-90 Hz protected in backing.
  - Target-stem re-amp: sub-protected (`>120 Hz`) M/S 8x-oversampled Class-A saturation -> 12-tap Lanczos-6 BBD stereo chorus above `900 Hz` -> `4.2%` warm BPM delay -> exact RMS restore.
  - Zero-STFT-framing full-mix chain: 4097-tap linear-phase FIR comb flattening (`<= 2.4 dB` cuts only), 8x-oversampled envelope-gated analog air regeneration above `15.2 kHz` (keeping `4-15 kHz` open), analog allpass cascade (`>5.4 kHz`), slow tonal breath (`±0.40 dB`), stereo-linked Lanczos-8 micro-tempo breath, elliptical `<95 Hz` sub-mono tightening + M/S 3D width bloom (`+0.75 dB` Side `>350 Hz`), 8x M/S Class-A sheen, 2049-tap linear-phase mastering contour (`+0.45 dB @ 55 Hz`, `-0.55 dB @ 240 Hz`, `+0.30 dB @ 9.5 kHz`), and `1.2%` console crosstalk.
- **Classic profile `vocal-dance`** (8x / 384 kHz oversampled Balanced-HiFi 4-stem Vocal EDM / Progressive House / Dance-Pop chain):
  - 87.5%-overlap exact additive 4-way Wiener partition (`Vocals + Drums + Bass + Synth/Melodic`, sub-85 Hz kept in Drums + Bass).
  - Per-stem chains: Vocals (peak-only de-ess `7.5-11.5 kHz`, 8x triode warmth, clean `2.2%` short studio plate), Drums (`18%` sub-105 Hz protected dry parallel 8x tape drum bus with zero room haze), Bass (sub-115 Hz protected clean 8x analog warmth), Synth/Melodic (8x Class-A warmth + `>950 Hz` Lanczos-6 BBD sheen + clean `2.8%` BPM stereo delay).
  - Full-mix Balanced-HiFi vocal-dance chain: 4097-tap comb FIR (`<= 2.8 dB`), 8x analog HF regeneration above `11.2 kHz` (`82%` replace, smooth open air to `22.6 kHz`), hybrid 5-stage allpass (stereo-linked `2.6/4.1 kHz` mid + gentle high-band L/R `5.4-14.5 kHz` preserving exact mono focus), `2.2%` tight early-reflection glue, true dual-mono 3-band bus glue (`<= 0.95 dB` GR, skipped when `--no-limiter` is passed), smooth `±0.40 dB` dual-mono analog console L/R EQ tolerances, wobble-free constant `+1.25%` tape varispeed (zero vocal pitch warble), elliptical `<90 Hz` sub-mono + subtle air width, dual-mono 8x Class-A output transformers, 2049-tap linear-phase tonal lock (`35 Hz - 16 kHz` matched to original), and `1.2%` console crosstalk.
- **Profile `rock`** (8x / 384 kHz oversampled guitar/band per-stem studio chain):
  - 87.5%-overlap exact additive 4-way Wiener partition (`Vocals + Drums + Guitar + Bass/Rest == original`, error `~1e-12`, sub-85 Hz kept in Drums + Bass).
  - Per-stem studio rock chains: Vocals (dynamic de-ess `6.5-11.5 kHz`, U47/Neve tone shaping, 8x tube preamp, `5%` diffused stereo studio plate, vocal allpass), Drums (`20%` New York parallel 8x tape drum bus, `6.5%` stereo drum room, cymbal allpass), Guitar (minimum-phase 4x12 cab curve with `7.8 kHz` speaker cone rolloff, 8x Class-A tube warmth, subtle Lanczos-4 width), Bass (`5.2 kHz` LP stripping ultrasonic shelf and 50 Hz codec spikes + 8x mid-growl).
  - Full-mix rock chain: 4097-tap linear-phase comb FIR (`<= 3.0 dB` cuts only), 15-ips tape rolloff (`10.5 kHz`) + 8x-oversampled envelope-gated analog HF harmonic regeneration, 5-stage allpass dispersion, `4.2%` tight shared live-room glue, `1.8:1` 3-band analog bus glue, `-1.1 dB @ 180 Hz` low-mid de-mud, `+1.15%` tape varispeed (configurable via `--varispeed-pct`) + human drummer phrase/bar pocket via Lanczos-8, elliptical `<105 Hz` sub-mono + M/S width bloom (`+0.70 dB` Side `>300 Hz`), 8x M/S Class-A sheen, and `2%` analog console crosstalk.
- **Profile `hiphop`** (8x / 384 kHz oversampled vocal/drum/bass-led studio chain for Hip-Hop, Trap, R&B, Vocal Pop, Soul, Afrobeats):
  - 87.5%-overlap exact additive 4-way Wiener partition (`Vocals + Drums + Bass + Sample/Melodic == original`, sub-85 Hz kept in Drums + Bass).
  - Per-stem chains: Vocals (gentle dynamic de-ess `6.5-11.2 kHz`, C800G/Neve tone shaping, 8x tube preamp, tight `3.4%` studio plate, vocal allpass), Drums (`22%` sub-95 Hz protected parallel 8x tape drum bus, tight `3.6%` booth, hat/snare allpass), Bass (`4.5 kHz` LP + 8x upper-bass harmonics above `95 Hz`), Sample/Melodic (8x Class-A vinyl/Neve warmth + Lanczos-6 BBD stereo width).
  - Full-mix hip-hop chain: 4097-tap linear-phase comb FIR (`<= 3.0 dB`), 8x analog HF regeneration above `10.8 kHz` (open to `21.5 kHz`), 5-stage allpass, `2.4%` tight room glue, sub-friendly 3-band analog bus glue, `+1.0 dB @ 58 Hz` / `-1.0 dB @ 190 Hz` / `+1.4 dB @ 6.8 kHz` / `+1.0 dB @ 12.5 kHz` contour, `+1.10%` MPC/tape varispeed + tight groove pocket via Lanczos-8, elliptical `<95 Hz` sub-mono + M/S bloom (`+0.75 dB` Side `>320 Hz`), 8x M/S Class-A sheen, and `1.8%` console crosstalk.
- **Profile `acoustic`** (8x / 384 kHz oversampled unplugged/jazz/classical/orchestral chain):
  - 87.5%-overlap exact additive 4-way Wiener partition (`Vocals + Keys/Strings + Acoustic/Other + Bass/Light Perc`, sub-80 Hz protected) with energy-adaptive ribbon/condenser 8x warmth and natural wooden hall ambience (no heavy drum crush or 4x12 guitar cab).
  - Full-mix acoustic chain: 4097-tap comb FIR (`<= 2.6 dB`), 8x analog HF regeneration above `11.8 kHz`, 4-stage allpass, `3.8%` wooden hall glue, ultra-gentle `1.4:1` dynamic preservation, pitch-true `0.0%` default varispeed + rubato micro-timing, gentle `<80 Hz` sub tightening + M/S bloom, 8x M/S Class-A sheen, and `1.6%` console crosstalk.
- **Energy-adaptive per-stem drive and true-peak safety.** Multi-stem profiles (`vocal-dance`, `rock`, `hiphop`, `acoustic`) scale saturation and ambience by each stem's share of mix energy (`0.80x` to `1.18x`). The default is `--oversample 8`. Use `--oversample 4` for faster processing. After loudness matching, audition and full renders check for peaks between samples. At `-1.2 dBTP` or higher, the engine applies the soft-knee ceiling and rechecks the processed audio. Keeping peaks at or below `-1.0 dBTP` takes priority over exact loudness matching. With `--no-limiter`, only gain-based sample protection at `-0.5 dBFS` remains.
- **Strict LUFS-matched 24-bit TPDF export**: writes clean 44-byte 24-bit PCM WAVs with true 1-LSB triangular-PDF (TPDF) dither (plus optional `--also-float32` archival WAV and `--mp3` metadata-free 320 kbps MP3 export in `full` mode). In `audition` mode, exports `[Original 1] -> 1s silence -> [Processed 1] -> 2s silence -> [Original 2] -> 1s silence -> [Processed 2]`, loudness-matched per pair.

### Step 3: Mandatory Ear Check & Ablation Gate
Directly audition the exported clips (especially any quiet/exposed intro, hook, and vocal chorus). If you hear any dullness, phase shift, or artifacts:
1. For 84, compare 73 first to isolate the drum adjustment. For classic processing, test `--skip-stem-reamp` and `--skip-mix-cleanup` separately.
2. Adjust only the offending stage and re-audition before sharing with the user.

Present the comparison WAV, playback order and before/after table. Wait for audition approval unless the user already requested a full render.

### Step 4: Render & QA-Verify the Full-Length 24-Bit Master
Use the same finish, profile, tempo and stems as the approved audition. For a direct full render, apply the requested settings. This example selects 84.

```bash
python3 ./scripts/clean_analog_master.py \
  --input "/path/to/original.wav" \
  --stems-dir "/path/to/stems" \
  --profile vocal-dance --fidelity 84 \
  --out-dir "/path/to/output" \
  --mode full
```

With Rap Focus, 84 or 73, verify the JSON report beside the WAV. Confirm the requested finish, file hash, frame count, zero clipping, both true peaks at or below −1 dBTP, and loudness within 0.05 LU of the reported `target_lufs`. For Rap Focus, verify `profile=hiphop`, `fidelity=rap`, `varispeed_pct=0` and the alignment checks. Report the measured timing changes and any limitations. The optional float file is a copy of the final 24-bit samples.

Before delivering the full-length master, verify and report the following.
- Format & header: original sample rate, 24-bit stereo PCM WAV (1-LSB TPDF dither), exact duration/sample count, clean 44-byte RIFF/WAVE header (zero leftover generator metadata).
- Check integrated LUFS, LRA, true peak, HF transient crest factor (`6–16 kHz`) and absence of clipping, NaNs or infinities. Verify `<= -1.0 dBTP` with the limiter enabled. With `--no-limiter`, report the measured true peak and flag any overs for downstream mastering.
- Stereo & tonal fidelity: L/R correlation, mono-sum level delta, band deltas (`30 Hz – 22 kHz`), stationary ripple std reduction, and HF cliff drop reduction.
- Direct ear check on at least 4 spot clips written by the script (quiet intro, main hook, verse/chorus, bridge/outro).
