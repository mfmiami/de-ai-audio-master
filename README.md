# DeAI Audio

<img align="right" src="https://deaiaudio.app/deai-icon.png" alt="" width="72" height="72">

DeAI Audio uses original stems or locally generated stems to smooth harsh highs and bring out detail in AI-generated music. It can help remove audio cues that some AI detectors look for. Results vary by track and detector.

**[Try DeAI Audio in your browser](https://deaiaudio.app)** · **100% free** · No installation or account required.

All audio processing runs in your browser. Your mix and stems stay on your device.

Select **Load demo** to try the app without your own files. For your own song, choose a 44.1, 48 or 96 kHz stereo WAV mix. Add aligned WAV stems individually or from a ZIP, including one lead vocal and one drum stem, or choose **Generate stems** (beta) if you only have the mix. Start with the suggested preset or choose **Drum Match**, **Clean Blend** or **Rap Focus**. Use Smart Preview to try a passage, compare two presets against the original or run a blind three-preset shootout. Check the same passage in the full 24-bit export.

## What's new

**[v2.17.0](https://github.com/mfmiami/de-ai-audio-master/releases/tag/v2.17.0)** adds [Smart Preset Shootout](#smart-preset-shootout), [six playback modes](#playback-simulation) and [preview-to-final checks](#check-a-preview-against-the-full-export) to the CLI. Compare three presets blind, choose a favorite and check the same passages in the finished WAV. The cleanup processing and defaults are unchanged.

**[v2.16.0](https://github.com/mfmiami/de-ai-audio-master/releases/tag/v2.16.0)** brings [Smart Preview 2.0 and blind A/B listening](#smart-preview-and-ab-listening) to the CLI. Find passages where the vocal stands out, the beat hits hardest or the dynamics change. Review listening cues, hear what changed, [inspect the stems](#inspect-the-stems) and [reopen a project](#save-and-reopen-a-project) locally. The cleanup presets, default settings and audio processing are unchanged.

**[v2.15.0](https://github.com/mfmiami/de-ai-audio-master/releases/tag/v2.15.0)** brings [Smart Import](#smart-import) to the CLI. Check a folder or ZIP of stems, mix 44.1, 48 and 96 kHz WAVs, assign instrument roles and review timing corrections before rendering. A local estimate helps you choose between a short preview and a full render. The presets, automatic peak protection and default detail setting stay the same.

**[v2.14.1](https://github.com/mfmiami/de-ai-audio-master/releases/tag/v2.14.1)** brings [automatic peak protection](#automatic-peak-protection) to the CLI. If a loud mix stopped at the studio headroom check, rerun the same command. The CLI can now finish the export at a slightly lower level. No new flag is needed.

**[v2.14.0](https://github.com/mfmiami/de-ai-audio-master/releases/tag/v2.14.0)** adds the optional [stem splitter beta](#stem-splitter-beta) to the CLI. Export four 24-bit WAVs or go straight to Smart Preview and cleanup. A mix can now end between 20 ms boundaries. You can keep the last frame without trimming or padding the WAV yourself.

**[v2.13.0](https://github.com/mfmiami/de-ai-audio-master/releases/tag/v2.13.0)** brings [Smart Preview and A/B listening](#smart-preview-and-ab-listening) to the CLI. Try a short passage or compare two full renders. Open the offline listening page to switch takes at the same point, loop highlighted changes and read the quality dashboard. Each run keeps its own files.

[High Frequency Detail](#high-frequency-detail) defaults to **Off**. Choose Adaptive to follow the [recommendation](#smart-recommendations).

**v2.11.0** introduced [Rap Focus](#rap-focus-for-hip-hop) for hip-hop mixes. It gives vocals and drums separate room sounds, protects drum attacks and keeps the bass out of the added ambience. Choose it with `--profile hiphop --fidelity rap` in the CLI or request Rap Focus in the installed skill.

In the CLI, [Vocal Dance 84](ai-audio-clean-master/COMPARISONS.md) corresponds to **Drum Match** and remains the default for compatible Vocal Dance sessions. Choose **73** (**Clean Blend**) for the same blend without the extra drum adjustment.

> **Work in progress:** This tool has been verified on electronic/synth, vocal-led dance/EDM, guitar-driven rock, and vocal/drum-driven hip-hop tracks, and includes an `acoustic` archetype for unplugged, jazz, and classical mixes. Always run the audition pass first and trust your ears.

## Run it standalone (no AI agent required)

This repository contains the Python version of DeAI Audio. Use the command line, launch the offline web interface or use the included [skill for Antigravity, Claude Code, Claude Desktop and OpenAI Codex](#optional-use-with-an-ai-agent-antigravity-claude-codex).

Standard WAV processing runs offline on your CPU with NumPy, SciPy and SoundFile. Audio processing requires no uploads, API calls or tokens. Install FFmpeg for [Rap Focus](#rap-focus-for-hip-hop), 84, 73, other numbered comparisons or MP3 export.

### Option 1 · Classic processing with a single script

The single-file command runs the classic profiles. For Smart Import, the splitter, Rap Focus, 84 or 73, install the package below or extract the complete [skill ZIP](./dist/ai-audio-clean-master-v2-skill.zip).

```bash
# Audition pass first (--profile auto detects electronic, vocal-dance, rock, hiphop, or acoustic from stems or stereo mix)
uv run https://raw.githubusercontent.com/mfmiami/de-ai-audio-master/main/ai-audio-clean-master/scripts/clean_analog_master.py \
  --input "/path/to/track.wav" \
  --stems-dir "/path/to/stems" \
  --profile auto \
  --mode audition

# Full 24-bit master (add --mp3 for a metadata-free 320 kbps MP3, or --no-limiter to bypass bus compression & peak limiting)
uv run https://raw.githubusercontent.com/mfmiami/de-ai-audio-master/main/ai-audio-clean-master/scripts/clean_analog_master.py \
  --input "/path/to/track.wav" \
  --stems-dir "/path/to/stems" \
  --profile auto \
  --mode full \
  --mp3
```

### Option 2: Installable CLI + local web UI (`pipx` or `pip`)

```bash
pipx install git+https://github.com/mfmiami/de-ai-audio-master.git
# or inside a venv:
# pip install git+https://github.com/mfmiami/de-ai-audio-master.git
```

The package installs three commands.

```bash
# 1. Standalone CLI (single track OR a whole folder of WAVs in batch mode)
deai-master --input "/path/to/track.wav" --stems-dir "/path/to/stems" --profile auto --mode audition
deai-master --input "/path/to/album_folder" --profile auto --mode full --also-float32

# 2. Local browser UI (100% offline, zero extra dependencies)
deai-master-ui --open

# 3. Full-length Vocal Dance comparisons (requires FFmpeg and aligned stereo stems)
deai-master-compare --input "mix.wav" --stems-dir "mix Stems" --bpm 128 --versions 73 84 --out-dir out/comparisons
```

The local web interface at `http://127.0.0.1:8765` offers Vocal Dance finish selection, playback controls for matched auditions and downloads of the master and its measurement report.

## Smart Import

Use the installed CLI or the complete [skill ZIP](./dist/ai-audio-clean-master-v2-skill.zip). Keep the stereo mix separate from its stems. For Drum Match, Clean Blend and Rap Focus, include one lead vocal, one drum stem and any additional instruments.

Start with `--preflight`. It prints a JSON report and stops before rendering, splitting or downloading models. Include the same preset, mode and comparison flags you plan to use. `--estimate` is an alias.

```bash
# Check a ZIP with two filenames the app cannot identify on its own.
deai-master --input "Song.wav" --stems-zip "Song Stems.zip" \
  --stem-role "01.wav=lead" --stem-role "02.wav=drums" \
  --mode preview --fidelity 84 --compare-with 73 --preflight

# After reviewing any proposed corrections, preview the pair.
deai-master --input "Song.wav" --stems-zip "Song Stems.zip" \
  --stem-role "01.wav=lead" --stem-role "02.wav=drums" \
  --mode preview --fidelity 84 --compare-with 73 --auto-align --out-dir out

# Estimate a local split without fetching the model or generating stems.
deai-master --input "Song.wav" --split-only --split-stems quick --preflight
```

| What to check | How it works |
| --- | --- |
| WAV format | Stock presets and the splitter accept stereo PCM (16, 24 or 32-bit) and float WAVs at 44.1, 48 or 96 kHz. Rates can differ across parts. The CLI converts temporary copies to 48 kHz, rounding duration to the nearest frame. Native 48 kHz files skip conversion. Full stock exports stay 24-bit, 48 kHz. |
| Stem files | Supply `--stems-dir "Song Stems"` or `--stems-zip "Song Stems.zip"`. Batch mode looks for a sibling stem folder before a matching ZIP. ZIPs may contain subfolders. Use unique WAV filenames and unencrypted stored or deflated entries, up to 64 WAVs, 500 MB each and 3 GB expanded in total. |
| Roles | Check `stems[].role`. Repeat `--stem-role "filename.wav=role"` as needed. Choose `lead`, `backing`, `drums`, `bass`, `percussion`, `guitar`, `keys`, `strings`, `brass`, `synth` or `other`. With split exports, choose only one Other version. |
| Timing | Check `issues` and `corrections` if `ready` is false. Positive `shift_earlier_frames` moves both channels earlier. Negative values delay them. Positive `end_pad_frames` adds silence and negative values trim silence. Counts use the 48 kHz timeline. |
| Resources | `estimate` shows a CPU time range, estimated working memory by stage, hardware hints and a suggested first pass. Estimates exclude import, model downloads and retries. Installed RAM is different from currently free memory. |

`--auto-align` is optional. It can correct a consistent offset up to 250 ms and reconcile length differences up to two seconds. The tool compares the beginning, middle and end, checks the corrected stem sum against the mix and refuses to cut nonzero samples. One extra silent end frame is already accepted. If a take drifts or fails validation, re-export aligned stems from the same session. Reuse your role and timing options for each run. Temporary files are removed when the command exits.

The same options work with `deai-master-compare`. Supply `--bpm` and `--out-dir` for an actual numbered comparison. Classic keeps its native sample rate and needs matching stem rates and lengths. Role assignment and automatic timing correction apply to the stock stem workflow.

## Stem splitter (beta)

Use your original, aligned stems when available. For a stereo mix alone, install the full CLI or extract the full skill and install [Node.js 22 or newer](https://nodejs.org/). No npm setup is needed. Normal cleanup does not require Node. The optional splitter runs on the CPU and accepts one stereo WAV at a time at 44.1, 48 or 96 kHz, 2–320 seconds and up to 240 MB at the 48 kHz processing rate, in uncompressed PCM (16, 24 or 32-bit) or floating point. FFmpeg is needed for the stock cleanup presets. Splitting alone works without it.

```bash
# Export the four stems with Detailed, then stop.
deai-master --input mix.wav --split-only --out-dir out

# Reuse those stems for a 24-second comparison without splitting again.
deai-master --input mix.wav --stems-dir out/mix-Split-Detailed/stems \
  --mode preview --fidelity 84 --compare-with 73 --out-dir out

# Split and clean in one pass. Explicitly request a full Drum Match render.
deai-master --input mix.wav --split-stems quick --fidelity 84 --mode full --out-dir out
```

With `--split-stems`, the default Auto profile and Auto fidelity use Smart preset selection. Without a render mode the usual audition default applies. `--split-only` implies Detailed unless you add `--split-stems quick`. Keep `--stems-dir` and splitting in separate commands.

| Setting | When to use it |
|---|---|
| `--split-stems detailed` | Start here for a finished song. Uses the 4-, 5- and 2-stem Spleeter models, about 197 MB in total. |
| `--split-stems quick` | Try a faster first pass with just the 4-stem model, about 79 MB. |
| `--split-other clean` | Default when available. Reduces bleed in the backing track and can soften quiet instruments. Falls back to Full when there is no separate Clean take. |
| `--split-other full` | Keep the entire remainder for remixing. The four Full stems sum back to the source after the shared gain and 24-bit rounding. |
| `--models-dir PATH` | Set the model cache. The default is `~/.cache/deai-audio/spleeter-v1.4.0`. |
| `--offline` | Only use cached models. Missing or corrupt models stop the split. |

On first use the splitter fetches only the required model files from [deaiaudio.app](https://deaiaudio.app) and checks their SHA-256 hashes. Your audio stays local. Quick and Detailed share the four-stem files. For an offline machine, copy the populated cache there and point `--models-dir` at the folder containing the ONNX files.

Each run creates a new numbered folder if needed. Use its **stems/** subfolder for cleanup. It contains Vocals, Drums, Bass and one Other WAV, all stereo 24-bit at the imported 48 kHz frame count. **alternate/** holds the other backing version when available. Never mix both backing tracks together. **split.json** records the model, choices, shared gain (`scale`), processing time and maximum absolute error of the printed Full sum (`fullSumPeakError`). A close sum checks reconstruction only. Listen to the separate tracks for vocal leakage, softened attacks and missing instruments.

The CLI and [public browser app](https://deaiaudio.app) use the same separation and refinement methods. The browser can use WebGPU, so results can differ slightly. The optional local Python web interface accepts existing stems. See the [Spleeter weights and attribution](ai-audio-clean-master/scripts/deai_compare/split/lib/SPLEETER-LICENSE.txt), [ONNX Runtime license](ai-audio-clean-master/scripts/deai_compare/split/lib/ORT-LICENSE.txt) and [third-party notices](ai-audio-clean-master/scripts/deai_compare/split/lib/ort-1.30/ThirdPartyNotices.txt).

## Smart Preset Shootout

Compare **Drum Match** (`84`), **Clean Blend** (`73`) and **Rap Focus** (`rap`) before committing to a full export. Use the installed `deai-master` command or the main script from the complete skill folder. You’ll need FFmpeg, a stereo mix and matching stems.

```sh
# See the planned passages and estimated resources without rendering.
deai-master --input "mix.wav" --stems-dir "mix Stems" --shootout --preflight

# Render three short WAVs per passage and save the inputs and settings.
deai-master --input "mix.wav" --stems-dir "mix Stems" --shootout \
  --save-project "mix-project.json" --out-dir "Listening"
```

Open **Listening/mix-Shootout/Listen.html**. Press **1**, **2** or **3** to switch at the same position, or **X** to cycle through the samples. Levels are matched and the order is randomized for each passage. Listen to all three, then vote or select **No preference**. Votes stay in the tab and reset on reload.

Your votes decide between presets that pass the peak checks. If votes tie, the player looks for a clear difference in typical change from the original across shared measurements. It falls back to the import suggestion when that preset is among the tied leaders. You can choose another preset. The result shows the options for the full render.

- By default the CLI looks for up to three distinct vocal, energy and dynamics passages. When no focus is reliable, it uses one suggested passage. For a faster comparison, add `--preview-focus suggested`, `--preview-focus vocals`, `--preview-focus energy`, `--preview-focus dynamics` or `--preview-start 45`.
- All three presets use the same tempo, 0% global varispeed and High Frequency Detail off. Use `--preview-seconds 20`, `24` (default) or `30`. A full set of nine 24-second previews takes about 62 MB.
- The shootout uses the three stock presets. For custom detail settings, a difference signal or a pair of full songs, use [Smart Preview and A/B listening](#smart-preview-and-ab-listening).

### Playback simulation

The **Playback** menu works in the local listening, shootout, inspection and preview check pages. **Studio** plays unfiltered stereo. Try **Smartphone** for a narrow-band mono check, **Car** for bass balance, **Small speakers** for reduced bass, **Mono** for cancellation or **Low volume** for a quieter listen at −18 dB. The settings only affect what you hear.

Studio works directly from the listening folder. For simulations, your browser may need permission to read the WAVs. Choose the folder containing the page, or select its WAV files together. The player verifies the session files locally. Nothing is uploaded. The stem inspector uses its existing monitor files.

### Check a preview against the full export

If Clean Blend was your pick, run the following command. Substitute `84` or `rap` for the other presets. Use the actual folder name printed by the CLI, including any numeric suffix.

```sh
deai-master --project "mix-project.json" --mode full --fidelity 73 \
  --check-preview "Listening/mix-Shootout" --out-dir "Final"
```

`--check-preview` implies full mode and the listening dashboard. You can also provide a single preview folder, an all-passages preview folder or its `session.json`. Use a CLI v2.17.0 preview with the same mix, stems, roles, timing, BPM, preset and resolved detail. The CLI checks the source audio and preview WAVs before rendering. Add `--preflight` to verify the pairing first. With generated stems, reuse the saved project or the existing stem folder.

Open **Final/mix-Full/Listen.html** and follow **Compare previews with the full export**. Each row compares the printed preview with the same frames of the full 24-bit WAV. Select a row to switch between them. Toggle **Match levels** to hear the original loudness difference. The short clips in **Review/** are listening copies. Deliver the full WAV in the parent folder.

| Measurement | What prompts a second listen |
| --- | --- |
| Loudness | At least 0.5 LU in either direction, measured as final minus preview |
| Drum impact or vocal detail | At least 1 dB of change after matching loudness |
| Stereo width | At least 1.5 dB of change after matching loudness |

The last two rows use the 90th percentile of absolute changes. A dash means fewer than three usable events or six stereo windows. Flagged changes can arise from extra musical context in the full render. Use the cues to listen before deciding. The full session’s `preview_check.comparisons` records the measurements, flags and song-relative cue times in seconds. For a compact copy without source filenames or audio, use **Review/checks.json**.

## Smart Preview and A/B listening

Install the CLI or extract the complete [skill ZIP](./dist/ai-audio-clean-master-v2-skill.zip) and install FFmpeg. Use a stereo 44.1, 48 or 96 kHz WAV and its aligned stereo stems, including one lead vocal and one drum stem. Put the original mix outside the stem folder. These examples use the same inputs and keep the original pitch and duration.

```sh
# Try the suggested 24-second passage with Drum Match and Clean Blend.
deai-master --input "mix.wav" --stems-dir "mix Stems" \
  --mode preview --fidelity 84 --compare-with 73 --out-dir "Listening"

# Hear Rap Focus against Drum Match with Adaptive detail from 1:10.
deai-master --input "mix.wav" --stems-dir "mix Stems" \
  --mode preview --preview-start 70 --preview-seconds 20 \
  --fidelity rap --compare-with adaptive --out-dir "Listening"

# Render both full songs with the first pair of settings.
deai-master --input "mix.wav" --stems-dir "mix Stems" \
  --mode full --fidelity 84 --compare-with 73 --out-dir "Listening"
```

Open **Listen.html** in the folder printed by the command. Keep the WAVs beside it. Use **1** for Original, **2** for A, **3** for B and **X** to switch between takes. Click a colored marker or a labeled change to hear a six-second loop. Press **L** to release it. The page works locally with relative audio files. Its folder also contains your reference audio, so consider which files you want to share.

| Setting | What it does |
| --- | --- |
| `--mode preview` | Checks full-song alignment and tempo, then processes the selected passage with up to three seconds of context on each side. The extra context is removed before export. |
| `--preview-seconds 20`, `24` or `30` | Sets the preview length. The default is 24 seconds. Shorter songs use their entire duration. |
| `--preview-start 70` | Sets the start in seconds, rounded to a 20 ms boundary and kept within the track. Omit it to choose a passage using mix, lead and drum activity. |
| `--fidelity` and `--detail` | Choose take A. With both profile and fidelity on Auto, listening sessions apply the smart preset recommendation. Set `--bpm` to supply a known tempo. |
| `--compare-with` | Choose B from `84`, `73`, `rap`, `adaptive`, `natural-highs` or `vocal-air`. Detail names use Drum Match. A pair that resolves to the same sound stops before rendering. |
| `--mode full --dashboard` | Include the listening page with a single full render. Previews and pairs include it automatically. |

**Preset selection** · A preview, comparison or dashboard uses the stem presets. With automatic fidelity, an explicit Vocal Dance profile picks 84 and an explicit Hip-Hop profile picks Rap Focus. Use `--fidelity 84`, `73`, `rap` or `smart` to make your choice explicit.

Preview timing, a comparison or a dashboard starts a preview when the mode is omitted. The exception is `--check-preview`, which starts a full render. Existing commands without these options still default to `--mode audition`, which renders the full song before extracting listening pairs. Classic profiles and manual processing flags keep that original workflow. High Frequency Detail stays Off unless selected.

**Before exporting**, check the full song with the chosen settings. The short preview can sound slightly different because timing and dynamics depend on material outside the selection. Preview WAVs are labeled separately. A new numbered folder preserves earlier takes on repeat runs. The listening page includes a reference copy and 24-bit processed WAVs, so allow space for up to three audio files per passage plus any optional outputs.

### Choose what to listen for

```sh
# Review the proposed passages in JSON before writing any audio.
deai-master --input "mix.wav" --stems-dir "mix Stems" --preview-all --preflight

# Compare two takes on every available passage and keep a local project.
deai-master --input "mix.wav" --stems-dir "mix Stems" \
  --preview-all --fidelity 84 --compare-with 73 --difference \
  --save-project "mix-session.json" --save-preset "comparison.json" --out-dir "Listening"
```

Choose one passage with `--preview-focus vocals`, `energy` or `dynamics`. The selector scores half-second windows using the mix, lead and drums. `--preview-all` picks up to three distinct starts. Open **Listen.html** in the **mix-Previews** folder, then choose a passage. Some passages may overlap. When the requested focus is unavailable, the CLI labels the fallback **Suggested**. Use `--preview-start` on its own for an exact location.

- **Blind A/B** lets you choose two tracks, including the original. Try one, three or five rounds. Listen to both sides at matched loudness before voting. The player randomizes the labels each round and reveals your choices at the end. Closing the test clears the votes.
- **Listening recommendations** point to a timestamp and explain what to check by ear. The guide can say which take is closer to the original on a particular measurement. You decide which sounds better. The same cues appear in `takes[].listening_guide` in each passage’s **session.json**. The `song_seconds` value already includes the passage offset.
- **Difference** is optional. Add `--difference` to write one extra stereo 24-bit WAV per take. Select a take and toggle **Difference** to hear the level-matched take minus the original, with extra headroom. Timing changes can leave audible music in the difference. These files are listening aids only. Export the regular take for delivery.

### Save and reopen a project

```sh
# Check the saved inputs, then render the same pair as full songs.
deai-master --project "mix-session.json" --preflight
deai-master --project "mix-session.json" --mode full --out-dir "Final"

# Reuse the settings with another mix and its own stems.
deai-master --preset "comparison.json" --input "next.wav" --stems-dir "next Stems" \
  --preview-focus vocals --out-dir "Listening"
```

Save during a single-song render. Use a new JSON filename for each save. **Projects** keep relative paths, file checksums, settings, role assignments and timing choices. Keep the original mix and stem folder or ZIP, including generated stems if you used the splitter. If they move, supply the new paths with `--input` and `--stems-dir` or `--stems-zip`. The CLI verifies the audio files before starting. Changed audio needs a new project.

**Presets** leave out source paths, role assignments and manual start times. Review a saved BPM before using it with another song. Explicit command options override saved values. Both formats are local CLI recipes, separate from browser projects. They contain no audio and save no playback position or votes. You can also just reopen the existing **Listen.html** without rendering again.

### Inspect the stems

```sh
deai-master --input "mix.wav" --stems-dir "mix Stems" --inspect-stems --out-dir "Checks"
```

Open **Inspect.html** in the new **mix-Inspection** folder. Solo or mute parts, listen in stereo or mono, and switch between the original and the stem sum. Review levels, possible clipping, silent parts and timing in **inspection.json**. Differences can come from mastering on the original mix. Even an exact sum can hide bleed between parts.

You can substitute `--stems-zip "mix.zip"` or `--split-stems quick` for the stem folder. Inspection is a separate step and creates no master. The **monitor/** files contain local copies of the audio for offline playback. Allow about 0.51 MB per second for each stereo track, including the mix, or roughly 460 MB for a three-minute mix and four stems. Keep the inspection folder together and private. You can remove that folder after listening without affecting the sources.

### Reading the dashboard

The dashboard compares each take with the original. The table shows the 90th percentile of absolute changes. A marker identifies the largest signed change of at least 0.05 dB in its category. A dash means too little signal was available. Use these numbers to find passages to review by ear.

- **Drum impact** measures full-mix level during the first 25 ms of drum hits.
- **Vocal detail** measures full-mix energy at 4–10 kHz during the first 25 ms of lead entries. Other instruments can contribute.
- **Tonal balance** compares 4–16 kHz energy with 40 Hz–4 kHz energy.
- **Stereo width** compares the side and mid energy of the stereo signal.

The listening folder includes `session.json` with settings, timing, hashes and measurements. Highlight times are in seconds relative to each WAV. Add `start_frame / sample_rate` for the source timestamp. The page also compares each take’s loudness with the reference. Standard full renders of Drum Match, Clean Blend and Rap Focus also include `metrics.quality` in their JSON reports. The measurements describe signal changes and do not predict detector ratings.

## Automatic peak protection

Drum Match, Clean Blend, Rap Focus and the numbered comparisons aim for the original integrated loudness. If the mix runs out of headroom during processing, the CLI retries once at a lower level, turning down the mix and every stem together. This can take an extra pass. It restores as much level as the peaks allow. A final peak over −1 dBTP can also trigger a small reduction without a retry.

The adjustment uses one constant gain for both channels throughout the export. It adds no limiter and preserves the frame count. Protected exports aim for −1.1 dBTP or lower. The CLI rejects clipped output, true peaks over −1 dBTP on either the FFmpeg or 8× check, and loudness more than 0.05 LU from the effective target. Classic processing keeps its existing controls.

When protection runs, check the terminal or `metrics.headroom` in the JSON report. `working_gain_db` is the temporary change during processing. `gain_db` is the net change to the target, and `target_lufs` is the resulting loudness target. A net change of zero means the original target was safe. When a take needs a reduction, `Listen.html` matches playback to the quietest track. All WAVs keep their exported levels.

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

## Smart recommendations

Run the analysis first to see a suggested preset, the reason for it, an estimated tempo and any competing count. This reads the WAVs locally and writes no audio.

```sh
deai-master --input "mix.wav" --stems-dir "mix Stems" --recommend-only
deai-master --input "mix.wav" --stems-dir "mix Stems" --fidelity smart --mode full --out-dir "Smart export"
```

Use the default auto profile with `--fidelity smart`. For ordinary auditions and exports, `--fidelity auto` retains its previous behavior. Explicit `--fidelity 84`, `--fidelity 73` and `--fidelity rap` keep the chosen preset. Pass a known tempo with `--bpm 120` to override the estimate. Tempo sets effects timing for Drum Match and Clean Blend. Rap Focus records tempo for reference. All three use 0% global varispeed.

Smart checks alignment in both channels near the beginning, middle and end. Use matched stereo 44.1, 48 or 96 kHz WAVs, a separate mix, one lead vocal, one drum stem and any additional parts. Use at least two seconds of audio. An extra silent end frame is accepted automatically. Review larger differences with [Smart Import](#smart-import). Keep FFmpeg installed for full exports.

The suggestion uses drum and vocal attacks and relative bass and drum levels. It favors Clean Blend for sparse drums, Rap Focus for bass-led beats with frequent vocal attacks, and Drum Match for active drums. A short excerpt under 12 seconds defaults to Drum Match. Review the suggestion by ear. For tempo, the analysis compares the kick estimate to higher drum frequencies, the mix and a supporting instrument when available. Half-time counts, weak pulses and variable tempos may require a manual BPM. No external service or detector participates in the recommendation.

### Rap Focus for hip-hop

Choose **Rap Focus** with `--fidelity rap` for a rap or hip-hop mix with separate stems. The finish works with `--profile hiphop` or `--profile auto`. Selecting hip-hop alone keeps the classic settings. Automatic selection for every genre stays unchanged.

Use the installed `deai-master` command below or run `python3 -m deai_master.cli` from the repository root. For the downloaded skill, replace `deai-master` with `python3 scripts/clean_analog_master.py` from the extracted folder and keep the adjacent `deai_compare` directory intact.

```bash
deai-master --input "Song.wav" --stems-dir "Song Stems" \
  --profile hiphop --fidelity rap --mode audition --out-dir "Rap audition"
deai-master --input "Song.wav" --stems-dir "Song Stems" \
  --profile hiphop --fidelity rap --mode full --out-dir "Rap export"
```

Use FFmpeg and aligned 44.1, 48 or 96 kHz stereo WAVs at least two seconds long. Include exactly one lead vocal and one drum stem. A stem may end with one extra silent frame. Keep the original mix outside the stem folder. The renderer checks the sum of the stems near the beginning, middle and end. You can supply a known tempo with `--bpm` for the report.

Audition mode renders the whole song before cutting loudness-matched excerpts. Full mode writes a 24-bit WAV, a JSON report and listening excerpts. To process a folder, use `--input "Album"` and omit `--stems-dir`. Pair each mix with its own sibling folder, such as `Album/Song.wav` and `Album/Song Stems/`. The selected finish applies to every mix in that batch.

The finish processes vocals, drums, bass and instruments in four groups. It keeps the bass out of the additional room return, balances that return at 14.8% of the original RMS before its edge fades, and protects drum attacks. It uses 8× oversampling, 0% global varispeed and the same stereo-linked microtiming as the two standard presets. It keeps the original duration. Listen for a wider top end and compare the vocal in mono before choosing a take.

Leave room presets off, both cleanup stages on and the default seed in place. Rap Focus uses [automatic peak protection](#automatic-peak-protection) without a final limiter. Processing is local. The preset does not predict detector scores or establish the origin of a recording.

### Choose a Vocal Dance finish

| Choice | When to use it |
| --- | --- |
| `--fidelity auto` (default) | Use 84 for eligible Vocal Dance mixes. Other profiles, manual settings and unsupported formats keep their classic processing. |
| `--detail` | Defaults to `off`. Choose `adaptive` to follow the recommendation, or `natural-highs` or `vocal-air` for a manual Drum Match treatment. |
| `--fidelity smart` | Follow the local stem analysis and render at the suggested or manually supplied BPM. |
| `--fidelity 84` | Restore drum weight by adjusting the band below 705 Hz by up to 0.92 dB around hits. |
| `--fidelity 73` | Use the same three-band blend when you prefer the kick without the extra correction. |
| `--fidelity classic` | Keep the previous processing controls and profile speeds. |

Both 84 and 73 use individual stems, transient protection, section tonal matching, source-aware treble, a 16% room return and 0% global varispeed. The imported frame count is unchanged. The small stereo-linked timing movements remain. Both use [automatic peak protection](#automatic-peak-protection) without a final limiter.

Use aligned **44.1, 48 or 96 kHz stereo WAVs**, at least two seconds long with matching lengths after import. One extra silent frame at the end of a stem is allowed. Put the mix outside the stem folder. Include one lead vocal and one drum stem. Check musical alignment and use the actual tempo. The main command estimates BPM if omitted.

```bash
# Audition the default on a compatible Vocal Dance mix
deai-master --input "mix.wav" --stems-dir "mix Stems" --profile vocal-dance --mode audition

# Request an exact finish on a full-length master
deai-master --input "mix.wav" --stems-dir "mix Stems" --fidelity 84 --mode full
deai-master --input "mix.wav" --stems-dir "mix Stems" --fidelity 73 --mode full
```

An explicit 84 or 73 selects Vocal Dance when the profile is Auto and rejects incompatible settings. With both selectors on Auto, the genre detector decides first. For a known Vocal Dance track, select that profile or specify the finish. Automatic finish selection respects manual stem, tone, treble, limiter, room and bypass controls. Nonzero global speed, 4× oversampling, a custom seed or Python metering also select classic processing. Check `profile`, `fidelity` and `varispeed_pct` in the summary.

Auditions of 84 and 73 render the entire song in memory, then cut aligned, loudness-matched excerpts. This takes about as long as a full render. Full mode writes a 24-bit WAV, a JSON report and listening excerpts. With these finishes `--also-float32` copies the final 24-bit samples to a float file.

### Compare full-length masters

```bash
# One 84.wav and 84.json by default
deai-master-compare --input "mix.wav" --stems-dir "mix Stems" --bpm 128 --out-dir out/default

# Compare both and print drum and tonal errors
deai-master-compare --input "mix.wav" --stems-dir "mix Stems" --bpm 128 --versions 73 84 --out-dir out/pair
```

Use `--versions 73` for 73 alone. The [comparison guide](ai-audio-clean-master/COMPARISONS.md) covers all 43 treatments and the bundled `scripts/compare_vocal_dance.py` command. Comparisons require BPM and a fresh output location. Their reports include loudness, true peak, stereo balance, drum measurements and a SHA-256 checksum.

### Vocal Dance stems and room presets (v2.8.0)

Use `--individual-stems` to process aligned stems by instrument role. The original mix stays in the signal path. The engine adds only the change from each stem, with a combined RMS limit of 6% of the original mix. Add `--transient-protection` to reduce processing around attacks and correct drum peaks using the stereo timing map.

Choose a room preset in the local UI or pass `--room-preset` when auditioning or exporting. These examples use the same source and stems.

```bash
deai-master --input "mix.wav" --stems-dir "mix Stems" --profile vocal-dance --room-preset refined --mode audition
deai-master --input "mix.wav" --stems-dir "mix Stems" --profile vocal-dance --room-preset refined --mode full
```

| Preset | What you hear |
| --- | --- |
| `off` (default) | Disables the classic room preset. The built-in room in 84 and 73 stays active. |
| `reference` (53) | Separate vocal and instrument rooms with drum ducking. The bass stem stays dry. |
| `balanced` (56) | Adds a section-dependent cut of up to 0.75 dB at 4–10 kHz in the room side channel when it exceeds the original. |
| `refined` (58) | Builds on Balanced with 44 ms vocal pre-delay and softer early instrument reflections. The decay receives the energy removed from the first 40 ms. |

All three enabled presets set the room return to 16% of the dry signal's RMS after filtering and ducking, before summing. They enable individual stems, transient protection, section tonal matching, source-aware treble and 0% varispeed. They preserve duration and use a shared stereo timing map. The mix still receives normal peak protection unless you explicitly pass `--no-limiter`. Check drum definition, vocal clarity and the mono sum before choosing a preset.

Use a Vocal Dance mix and synchronized WAV stems with the same start time, sample rate (at least 32 kHz) and frame count. Include audible non-bass material. The tool checks sample rate and length. Confirm the musical alignment by ear. Auto must detect Vocal Dance if selected. Skipping either processing stage or requesting nonzero varispeed with a room preset raises an error.

The preset numbers refer to the listening comparisons that informed the designs. The engine measures each input directly, so a new export can differ from a saved comparison. Auditions calculate room corrections from their own excerpts. Each preset gets its own filename and a summary with `room_preset`, `room_rms_ratio` and per-stem details.

### Vocal Dance tone and treble controls (v2.7.0 / v2.7.1)

Classic Vocal Dance starts with the v2.6.2 whole-track tonal match and high-frequency regeneration. The CLI and local web UI offer two independent options.

| Setting | Effect |
| --- | --- |
| `--section-tonal-matching` | Matches the original mix’s local tonal balance with power-normalized (zero-mean) stereo-linked EQ curves blended on a six-second grid (preserving section loudness and bus glue, with aligned audition grid knots). |
| `--source-aware-treble` (experimental) | Analyzes overlapping frames and weights each channel by its energy in the 5.5–10 kHz band. Silent channels no longer suppress restoration. The blend above 11.2 kHz uses an equal-power crossfade. |

To use tonal matching alone, run the following command.

```bash
deai-master --input "mix.wav" --stems-dir "mix Stems" --profile vocal-dance --mode full --section-tonal-matching
```

Add `--source-aware-treble` for both controls, or use it alone for treble processing.
The options apply to the Vocal Dance mix bus in audition and full renders, including tracks that auto-route to Vocal Dance in a batch. The render summary records which controls were applied. The export filenames identify the active options so you can compare settings in a single output directory.

### Profiles (`--profile auto | electronic | vocal-dance | rock | hiphop | acoustic`)

Rather than chasing one-off presets per subgenre, the engine groups music into five 8x-oversampled (384 kHz internal) acoustic/stem-dominance archetypes with energy-adaptive per-stem drive scaling (`0.80x` to `1.18x`) so hybrid mixes like pop-rock, synth-trap, or vocal progressive house adapt smoothly (pass `--oversample 4` for faster batch CPU runs):

| Profile | Best for | Stem Split | Default Varispeed | Auto-Routing Signal |
| :--- | :--- | :--- | :---: | :--- |
| **`electronic`** | Instrumental/Synth-led EDM, House, Techno, Trance, Ambient | 2-way vocal-guarded (`Synth/Target` + `Backing`) | `0.0%` | Synth/Keys equal or exceed Vocals / wide stereo pad wall |
| **`vocal-dance`** | Vocal EDM, Progressive House, Dance-Pop, Electropop, Melodic Bass | Individual stems for 84 and 73, four groups for Classic | `0%` (84/73) or `+1.25%` (Classic) | Vocals beat Synth/Keys (`+3 dB` in `2-16 kHz`) while Synths stay active |
| **`rock`** | Rock, Metal, Indie, Punk, Country, Acoustic Band | 4-way (`Vocals` + `Drums` + `Guitar` + `Bass/Rest`) | `+1.15%` | Guitar dominates mix / live-band mid-high dynamics |
| **`hiphop`** | Hip-Hop, Trap, R&B, Vocal Pop, Soul, Afrobeats, Reggaeton | 4-way (`Vocals` + `Drums` + `Bass` + `Sample/Melodic`) | `+1.10%` classic, `0%` Rap Focus | Vocals + Drums dominate `2-16 kHz` (`>= +12 dB` over Synth) / punchy sub pulses |
| **`acoustic`** | Solo Piano, Jazz, Classical, Strings, Acoustic Vocal Ballads | 4-way (`Vocals` + `Keys/Strings` + `Acoustic` + `Bass/Perc`) | `0.0%` | Drums + Synth quiet or minimal `<120 Hz` sub energy |

### Classic profile processing

- **`electronic`**: Re-amps the dominant synth/bleed stem with 8x Class-A warmth, 12-tap Lanczos-6 BBD chorus, and subtle BPM delay; then applies 4097-tap linear-phase comb flattening, 8x-oversampled analog air above `15.2 kHz` (keeping `4 to 15 kHz` sparkling open), elliptical `<95 Hz` sub-mono tightening + M/S stereo bloom (`+0.75 dB` Side `>350 Hz`), a 2049-tap linear-phase mastering contour (`+0.45 dB @ 55 Hz`, `-0.55 dB @ 240 Hz`, `+0.30 dB @ 9.5 kHz`), and `1.2%` console crosstalk.
- **`vocal-dance`**: Energy-adaptive Balanced-HiFi 8x per-stem chains across all four groups (peak-only de-ess + 8x triode warmth + clean `2.2%` short studio plate on vocals, dry `18%` sub-105 Hz protected parallel tape drums with zero room haze, sub-115 Hz protected clean 8x bass warmth, and 8x Class-A + `>950 Hz` Lanczos-6 BBD sheen + `2.8%` clean BPM stereo delay on synths/keys), followed by 4097-tap comb FIR (`<= 2.8 dB`), `11.2 kHz` 8x analog HF regeneration (`82%` replace, open to `22.6 kHz`), hybrid 5-stage allpass (stereo-linked mid + gentle high-band L/R preserving exact mono focus), `2.2%` tight early-reflection glue, true dual-mono 3-band bus glue (`<= 0.95 dB` GR, skipped when `--no-limiter` is set), smooth `±0.40 dB` dual-mono analog console L/R EQ tolerances, wobble-free constant `+1.25%` tape varispeed, elliptical `<90 Hz` sub-mono + subtle air width, dual-mono 8x Class-A output transformers, 2049-tap linear-phase tonal lock (`35 Hz - 16 kHz` matched to original), and `1.2%` console crosstalk.
- **`rock`**: Energy-adaptive 8x per-stem chains (U47/Neve vocal de-ess/warmth + `5%` studio plate, `20%` New York parallel tape drum bus + `6.5%` drum room, minimum-phase 4x12 guitar cab with `7.8 kHz` cone rolloff, `5.2 kHz` bass LP), followed by 15-ips tape rolloff (`10.5 kHz`) + 8x analog HF harmonic regeneration, `4.2%` shared live-room glue, `1.8:1` 3-band bus glue, `-1.1 dB @ 180 Hz` de-mud cleanup, elliptical `<105 Hz` sub-mono + M/S bloom (`+0.70 dB` Side `>300 Hz`), `2%` console crosstalk, and `+1.15%` tape varispeed + human drummer pocket.
- **`hiphop`**: Energy-adaptive 8x per-stem chains (upfront dry vocal preamp + gentle de-ess + tight `3.4%` plate, `22%` sub-95 Hz protected parallel tape drum bus + tight `3.6%` booth, 808-safe `4.5 kHz` LP bass harmonics above `95 Hz`, and Class-A + Lanczos-6 BBD sample/keys warmth), followed by `10.8 kHz` 8x analog HF regeneration (open to `21.5 kHz`), `2.4%` tight studio glue, sub-friendly 3-band bus glue, balanced hip-hop contour (`+1.0 dB @ 58 Hz`, `-1.0 dB @ 190 Hz`, `+1.4 dB @ 6.8 kHz`, `+1.0 dB @ 12.5 kHz`), elliptical `<95 Hz` sub-mono + M/S bloom (`+0.75 dB` Side `>320 Hz`), `1.8%` console crosstalk, and `+1.10%` MPC/tape varispeed + tight groove pocket.
- **`acoustic`**: Energy-adaptive 8x ribbon/condenser chains (gentle vocal de-ess + wooden studio room, warm piano/strings hall depth, woody acoustic guitar shaping with zero 4x12 cab or drum crush, clean upright bass warmth), followed by `11.8 kHz` 8x analog HF regeneration, ultra-gentle `1.4:1` dynamic preservation (`<= 0.9 dB` GR), gentle `<80 Hz` sub tightening + M/S bloom, `1.6%` console crosstalk, and pitch-true `0.0%` default varispeed + natural rubato micro-timing.
- **`auto` (default)**: With `--stems-dir`, inspects fullband and `2 to 16 kHz` stem energy across all five archetypes. Without stems, runs a stereo-only spectral, Mid/Side, and transient-contrast classifier (pass `--profile vocal-dance` explicitly for stemless vocal EDM mixes). Pass `--varispeed-pct 0` on `vocal-dance`, `rock`, or `hiphop` whenever you need exact original pitch and duration for video sync or DAW stem alignment.

### Built-in regression test suite

Run the self-contained 5-archetype regression suite (synthesizes multi-stem fixtures for all five archetypes and verifies auto-routing, LUFS matching, `<= -1.0 dBTP` true-peak ceiling, clean 44-byte 24-bit headers, and metadata-free MP3 export):

```bash
python3 tests/test_regression.py
python3 -m unittest discover -s tests -v

# Optionally also verify stem and stereo-only auto-routing against your own local reference tracks:
python3 tests/test_regression.py --real-root "/path/to/reference_tracks"
```

### Built-in portability details

- Standard WAV mastering uses `ffmpeg ebur128` when available. Without FFmpeg, or with `--python-lufs`, it uses the built-in Python loudness and true-peak meter. Finishes 84 and 73 and the comparison command require FFmpeg.
- **Auto audition ranges**: `--audition-ranges auto` (the default) scans the track and picks an exposed opening, the strongest melodic/target-stem hook, and the densest chorus automatically.
- **Kick-band BPM detection**: When a Drums stem is present, BPM is measured from the 40 to 140 Hz kick band so the subtle analog delay tail locks to the real tempo instead of a subharmonic.
- **Batch folder mode**: Passing a folder to `--input` processes every `.wav` inside and automatically pairs sibling `<TrackName> Stems/` directories when they exist.

## What this actually fixes (and what it doesn't)

Tracks exported from generative music services usually share a handful of measurable technical artifacts:

- WAV header metadata left by the generator (like Suno's `LIST/INFO/ICMT` chunk). This script writes a plain 44-byte RIFF/WAVE header.
- Stationary narrowband comb resonances between 2.2 kHz and 18.2 kHz from the neural vocoder.
- A steep high-frequency cutoff around 18 to 20 kHz where the codec drops off.
- Overly static high-frequency phase alignment and sterile synth textures.
- Rigid, quantized timing.

The tool preserves the lyrics, performances and arrangement. It runs locally and cannot predict or guarantee third-party detector scores.

## Why the DSP chain is built this way

Earlier attempts using FluidSynth stem swaps, STFT sinusoidal peak tracking (`SMS`), random-phase resynthesis, raw room early reflections, or independent L/R time warping all caused audible problems: watery "MP3 birdie" artifacts on quiet intros, dull treble, or stereo flanging.

To avoid those issues, the script splits the work into two parts:

1. **Optional stem re-amp (if you have stems).** In `electronic` mode, it finds correlated bleed stems (`r > 0.35`), shields vocals with a `1.4x` weight, and runs an 87.5%-overlap additive 2-way Wiener split (`original == target_stem + backing` to `~1e-16` error, sub-90 Hz protected) with 8x Class-A warmth and Lanczos-6 BBD chorus. In classic `vocal-dance`, `rock`, `hiphop`, and `acoustic` modes, it runs an exact 4-way additive Wiener partition with energy-adaptive per-stem drive scaling (`0.80x` to `1.18x`) so every dominant stem gets dedicated 8x-oversampled studio processing while keeping sub-bass clean.
2. **Full-mix pass without STFT framing.** The full mix goes through a 4097-tap Blackman-windowed linear-phase FIR to cut stationary comb peaks, 8x-oversampled envelope-gated harmonic air regeneration (gated to zero in quiet gaps), a flat-magnitude 2nd-order allpass cascade, slow tonal drift, stereo-linked Lanczos-8 micro-timing variation (identical L/R read pointers so there is no flanging), elliptical sub-bass mono tightening + M/S width bloom, light 8x M/S Class-A bus saturation above 100 to 120 Hz, and console crosstalk.

Classic audition and full renders target the original integrated LUFS. After gain matching, the engine checks for peaks between samples. At `-1.2 dBTP` or higher it applies an oversampled soft-knee ceiling, then rechecks the processed signal to keep it at or below `-1.0 dBTP`. Peak safety takes priority if matching loudness would exceed the limit. Use `--no-limiter` to bypass bus compression and true-peak limiting for downstream mastering. This mode retains gain-only sample headroom protection at `-0.5 dBFS`.

Output is 24-bit PCM with TPDF dither and an optional 32-bit float file. If something sounds off on a specific track, use `--skip-stem-reamp` or `--skip-mix-cleanup` to isolate which pass caused it.

## Optional: Use with an AI agent (Antigravity, Claude, Codex)

You don't need an LLM to run the audio engine, but an AI agent is genuinely helpful when you want hands-off track auditing, custom ablation runs on tricky mixes, DSP tweaks, or (in Antigravity with Gemini) having the agent directly listen to spot clips to catch subtle vocal or intro artifacts before you hear them.

### Install the agent skill

From a cloned repo:

```bash
git clone https://github.com/mfmiami/de-ai-audio-master.git
cd de-ai-audio-master

./install.sh --all          # Antigravity + Claude Code + Codex
# or selectively:
./install.sh --antigravity
./install.sh --claude
./install.sh --codex
```

Or from [`dist/ai-audio-clean-master-v2-skill.zip`](./dist/ai-audio-clean-master-v2-skill.zip):

- **Claude.ai / Claude Desktop**: Settings -> Capabilities -> Skills -> upload the zip directly.
- **Claude Code**: `unzip ai-audio-clean-master-v2-skill.zip -d ~/.claude/skills/`
- **Codex**: `unzip ai-audio-clean-master-v2-skill.zip -d ~/.codex/skills/`
- **Antigravity**: `unzip ai-audio-clean-master-v2-skill.zip -d ~/.gemini/config/skills/`

### Harness guides & model recommendations

- [Antigravity setup and usage](./guides/antigravity.md)
- [Claude Code and Claude Desktop setup](./guides/claude.md)
- [OpenAI Codex setup](./guides/codex.md)
- [Model recommendations](./guides/models.md)

| Harness | Recommended | Faster / cheaper option | Can listen to `.wav` files directly? |
| :--- | :--- | :--- | :---: |
| **Antigravity** | Gemini 3 Pro / Gemini 2.5 Pro | Gemini 3 Flash / Gemini 2.5 Flash | Yes |
| **Claude Code / Desktop** | Claude Opus 4.6 | Claude Sonnet 4.6 | No (you listen to the audition WAV) |
| **OpenAI Codex** | GPT-5.3-Codex / GPT-5.4 | GPT-5-mini / o4-mini | No (you listen to the audition WAV) |

## Repo layout

```text
.
├── ai-audio-clean-master/             # Self-contained agent skill folder (PEP 723 script)
│   ├── SKILL.md
│   ├── agents/openai.yaml
│   ├── COMPARISONS.md
│   └── scripts/
│       ├── clean_analog_master.py
│       ├── compare_vocal_dance.py
│       └── deai_compare/              # Also packaged as deai_master.comparisons
├── deai_master/                       # Installable standalone package (CLI + offline web UI)
│   ├── __init__.py
│   ├── cli.py
│   ├── comparisons/                   # Source checkout import path for the shared renderer
│   ├── _engine.py
│   └── web_ui.py
├── dist/
│   └── ai-audio-clean-master-v2-skill.zip
├── guides/
│   ├── antigravity.md
│   ├── claude.md
│   ├── codex.md
│   └── models.md
├── tests/
│   ├── test_listening.py              # Preview, paired exports and retained runs
│   ├── test_listen.py                 # Offline player and escaped filenames
│   ├── test_preview.py                # Section selection and bounded reads
│   ├── test_quality.py                # Change measurements and marker timing
│   ├── test_fidelity.py               # Three-band blend, fades and drum correction
│   ├── test_fidelity_defaults.py      # Default routing, full master and audition parity
│   ├── test_rap.py                    # Rap Focus routing, alignment, stem separation and CLI
│   ├── test_comparison_io.py          # Stem selection and failed exports
│   ├── test_v290_experiments.py       # Comparison timing, metering and 24-bit output
│   ├── test_individual_stems.py       # Instrument roles, attack protection and return levels
│   ├── test_room_presets.py           # Presets, format, timing and validation
│   ├── test_room_ui.py                # Local UI controls and request handling
│   ├── test_peak_safety.py            # Intersample peaks, gain matching and bypass
│   ├── test_regression.py             # 5-archetype synthetic & real-track regression suite
│   └── test_vocal_dance_options.py    # Tone, treble, CLI and web UI
├── pyproject.toml
├── install.sh
├── requirements.txt
└── LICENSE
```

## License

MIT. See [LICENSE](./LICENSE).
