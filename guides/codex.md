# OpenAI Codex Guide

The skill folder includes both `SKILL.md` and `agents/openai.yaml`, so Codex CLI and the Codex app pick it up as `$ai-audio-clean-master`.

## 1. Prerequisites

```bash
brew install ffmpeg

python3 -m venv ~/.venvs/audio-master
~/.venvs/audio-master/bin/pip install numpy scipy soundfile
```

Install Node.js 22 or newer only if you plan to use the optional local stem splitter. On first use it downloads and verifies the Spleeter models. Audio stays on your machine.

## 2. Install the skill

Global install:

```bash
./install.sh --codex
```

Or from the zip:

```bash
mkdir -p ~/.codex/skills
unzip dist/ai-audio-clean-master-v2-skill.zip -d ~/.codex/skills/
```

Project-local install:

```bash
mkdir -p /path/to/your-project/.codex/skills
cp -R ai-audio-clean-master /path/to/your-project/.codex/skills/
```

Verify both `SKILL.md` and `agents/openai.yaml` are present, then start a fresh Codex session so the skill list refreshes:

```bash
ls -la ~/.codex/skills/ai-audio-clean-master/
ls -la ~/.codex/skills/ai-audio-clean-master/agents/
```

## 3. Model recommendations

- **GPT-5.3-Codex** (or **GPT-5.4**): Best default for inspecting stems, checking QA numbers carefully, and editing `scipy.signal` code when a track needs custom adjustments.
- **GPT-5-mini** / **o4-mini**: Good enough for routine `--mode audition` -> `--mode full` runs where you don't need any custom DSP edits.

## 4. Handling audio listening in Codex

Like Claude Code, Codex CLI does not natively hear `.wav` waveforms. Let Codex handle the stem audit, DSP run, and quantitative QA checks, and do the ear check yourself on the loudness-matched audition WAV (`afplay` or your DAW) before approving the full render.

## 5. Example prompts

Audition pass:

> Use `$ai-audio-clean-master` on `~/Downloads/MyTrack.wav` with stems in `~/Downloads/MyTrack Stems/`.
> Use `~/.venvs/audio-master/bin/python`.
> Check the format, WAV header chunks, stem correlations, and 15-second RMS map first, then build `--mode audition` covering an exposed intro/hook and the main chorus. Print the playback timestamps and QA table, and pause so I can listen.

Full render after listening:

> Audition sounds clean. Measure the kick BPM from the Drums stem, run `--mode full` with that `--bpm`, verify the 44-byte WAV header and QA summary, and copy the 24-bit master to `~/Downloads/`.

Drum Match, Clean Blend, Rap Focus and numbered comparisons handle loud peaks automatically. If the CLI lowers the export level, ask Codex for the source loudness, the adjusted target and the net gain change. Use `Listen.html` for a level-matched A/B comparison.

### Pick a preset blind and check the final WAV

> Use `$ai-audio-clean-master` to run Smart Preset Shootout on Song.wav and Song Stems. Check the inputs first, save a local project and give me the listening page. I’ll try Smartphone and Mono and tell you my choice.

> I picked Clean Blend. Reopen the project, render the full 24-bit WAV and check it against the shootout previews. Tell me which moments to listen to and give me the comparison page.

The [shootout](../README.md#smart-preset-shootout) keeps votes in the listening tab. Tell Codex your choice. Playback simulation leaves the WAVs unchanged. If prompted, select the WAVs beside the page together. The [preview check](../README.md#check-a-preview-against-the-full-export) uses the same frames from both printed WAVs. Keep the full WAV for delivery.

### Compare focused passages and save your settings

> Use `$ai-audio-clean-master` to check my mix and matching stems. Compare Drum Match and Clean Blend on the available vocal, energy and dynamics passages. Include difference monitoring, tell me where to listen and save a local CLI project. Give me the offline page so I can try Blind A/B.

> Reopen that CLI project and check that the original files still match. Inspect the stems in stereo and mono and flag possible timing issues before a full export.

Keep the original files with the project. The project JSON contains source references. The offline listening and inspection folders contain actual audio. See [Smart Preview and A/B listening](../README.md#smart-preview-and-ab-listening) for commands and storage estimates.

## 6. Use Rap Focus

With v2.17.0 installed, ask for Rap Focus explicitly to use `--profile hiphop --fidelity rap`. Choosing the hip-hop profile alone keeps classic processing. Rap Focus needs FFmpeg and aligned stereo WAVs with equal frame counts after import. Include one lead vocal stem and one drum stem.

> Use `$ai-audio-clean-master` to audition Rap Focus on `~/Downloads/Song.wav` with `~/Downloads/Song Stems`. Keep the original duration and compare the lead vocal, kick and hi-hats in stereo and mono.

> Export the same Rap Focus settings as a 24-bit WAV. Check the frame count, loudness and true peak against the source, and save the measurement report alongside the WAV.

## 7. Compare Vocal Dance treatments

Compatible Vocal Dance sessions still default to 84. Set the profile explicitly for a known Vocal Dance track. Choose 73 to skip the extra drum correction.

> Use `$ai-audio-clean-master` to compare Vocal Dance versions 73 and 84 on my 48 kHz mix and matching stems. Check the tempo and alignment, keep 16% room ambience and 0% global varispeed, and export the full-length 24-bit WAVs with measurement reports to a new directory.

See the [comparison guide](../ai-audio-clean-master/COMPARISONS.md) for stem requirements and the numbered treatments. FFmpeg is required. The main script accepts `--fidelity 84`, `--fidelity 73` and `--fidelity classic`. For 84 and 73 it renders the whole song in memory before taking its audition excerpts.

## 8. Practical notes

- **Workspace access**: If your Codex session is restricted to the current repo directory, either copy your track and stems into a scratch folder inside the workspace first or approve read/write access to `~/Downloads` when prompted.
- For a stereo mix without stems, omit `--stems-dir` and use the classic full-mix path. Rap Focus, 84 and 73 require stems.


## Smart recommendations and optional detail

Ask for a preset and tempo recommendation with your mix and aligned stems. The analysis uses `--recommend-only` and writes no audio. High Frequency Detail defaults to Off even with `--fidelity smart`. To follow both suggestions, ask for Smart with Adaptive High Frequency Detail. For a specific Drum Match treatment, choose Natural Highs or Vocal Air. Use the same setting for the audition and final export.

## Check a mix and its stems

> Use `$ai-audio-clean-master` to check Song.wav and Song Stems.zip. The lead vocal is 01.wav and the drums are 02.wav. Show me any timing differences and estimate the resources for a Drum Match preview before rendering.

[Smart Import](../README.md#smart-import) accepts stereo 44.1, 48 or 96 kHz WAVs. `--preflight` reports proposed timing changes and rough CPU time and RAM needs. Use `--auto-align` to apply verified fixes on copies. Repeat your `--stem-role` choices for the final export.

## Generate stems from a mix (beta)

Ask Codex to split one 44.1, 48 or 96 kHz stereo WAV using Detailed or Quick. For example, “Split my mix with Detailed, save the four 24-bit WAVs, then use the generated stems for Smart Preview.” Use `--split-only` for separation alone. See the [splitter guide](../README.md#stem-splitter-beta) for cache settings, the offline option and the two backing tracks.

## Smart Preview and local comparisons

> Use `$ai-audio-clean-master` to compare Drum Match and Clean Blend on a 24-second Smart Preview. Give me the listening page, WAVs and source timestamps for the highlighted changes. Keep all files local.

> Render my preferred Clean Blend take in full at the same BPM, include the quality dashboard and preserve the preview.

The main script accepts `--mode preview --fidelity 84 --compare-with 73` and `--mode full --fidelity 73 --dashboard` for these requests. Each run gets a separate folder. Keep `Listen.html`, `session.json` and the original and processed WAV files together. A preview is approximate. Verify the full song before delivery.
