# De-AI Audio Master

**New in v2.9.0** — [Vocal Dance comparisons](ai-audio-clean-master/COMPARISONS.md) let you render loudness-matched 24-bit WAVs with different treatments for vocal clarity, drum attacks, stereo width, room ambience and timing.

> **Work in progress:** This tool has been verified on electronic/synth, vocal-led dance/EDM, guitar-driven rock, and vocal/drum-driven hip-hop tracks, and includes an `acoustic` archetype for unplugged, jazz, and classical mixes. Always run the audition pass first and trust your ears.

A standalone, 100% local Python DSP tool for cleaning up common technical artifacts in AI-generated tracks (from tools like Suno or Udio) without wrecking the mix.

Standard WAV mastering runs offline on CPU with NumPy, SciPy and SoundFile. Install FFmpeg for the comparison command or MP3 export. You can use the command line, the local browser UI or the included skill for Antigravity, Claude Code, Claude Desktop and OpenAI Codex.

## Run it standalone (no AI agent required)

Every audio step happens locally on your machine. Nothing is uploaded anywhere, and there are zero API or token costs.

### Option 1: Zero-install one-liner with `uv`

Because the script embeds PEP 723 dependency metadata, you don't even have to clone the repo or create a virtualenv:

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

# 3. Full-length Vocal Dance comparisons (requires FFmpeg and 48 kHz stems)
deai-master-compare --input "mix.wav" --stems-dir "mix Stems" --bpm 128 --versions 19 34 38 --out-dir out/comparisons
```

The local web UI starts on `http://127.0.0.1:8765`, lets you pick a WAV, optional stems, profile (`Auto`, `Electronic / Synth`, `Vocal Dance / Pop-EDM`, `Rock / Guitar Band`, `Hip-Hop / R&B / Vocal-Drum`, or `Acoustic / Jazz / Classical`), and optional `No limiter / bus compressor` mode, plays the loudness-matched A/B audition right in the browser with jump buttons for each pair, prints the QA table, and exports the final 24-bit WAV (plus optional 32-bit float WAV and metadata-free 320 kbps MP3).

### Vocal Dance comparisons (v2.9.0)

Use `deai-master-compare` to compare a treatment with its control. For example, try 19 for protected parallel compression, 34 for frequency-dependent stereo balance and 38 for a room return that responds to the lead vocal. Each comparison uses 0% global varispeed and a 16% wet-to-dry RMS ratio. The [comparison guide](ai-audio-clean-master/COMPARISONS.md) covers the 31 released options, including the 07 control, and the additional local experiments in this checkout.

To compare the experimental finishes from this branch, use the repository command below. Version 70 applies a uniform direct blend. Version 73 varies the blend across the bass, vocal range and treble. Version 84 adds bass correction around drum hits. The JSON reports include drum peak, 25 ms RMS and crest factor errors.

```bash
python -m experiments.v290 --input "mix.wav" --stems-dir "mix Stems" --bpm 128 --versions 70 73 84 --out-dir out/fidelity
```

Supply the track tempo and aligned 48 kHz stereo WAVs with the same frame count in whole 20 ms blocks. Include one lead vocal and one drum stem. The command writes a full-length 24-bit WAV and a JSON measurement report for each requested version. It checks true peak and loudness before writing and preserves existing files.

Comparisons are available through the installed command and the bundled `scripts/compare_vocal_dance.py`. The regular mastering command, single-file download and browser UI keep their existing presets and defaults.

### Vocal Dance stems and room presets (v2.8.0)

Use `--individual-stems` to process aligned stems by instrument role. The original mix stays in the signal path. The engine adds only the change from each stem, with a combined RMS limit of 6% of the original mix. Add `--transient-protection` to reduce processing around attacks and correct drum peaks using the stereo timing map.

Choose a room preset in the local UI or pass `--room-preset` when auditioning or exporting. These examples use the same source and stems.

```bash
deai-master --input "mix.wav" --stems-dir "mix Stems" --profile vocal-dance --room-preset refined --mode audition
deai-master --input "mix.wav" --stems-dir "mix Stems" --profile vocal-dance --room-preset refined --mode full
```

| Preset | What you hear |
| --- | --- |
| `off` (default) | Keeps previous settings and allows individual controls. |
| `reference` (53) | Separate vocal and instrument rooms with drum ducking. The bass stem stays dry. |
| `balanced` (56) | Adds a section-dependent cut of up to 0.75 dB at 4–10 kHz in the room side channel when it exceeds the original. |
| `refined` (58) | Builds on Balanced with 44 ms vocal pre-delay and softer early instrument reflections. The decay receives the energy removed from the first 40 ms. |

All three enabled presets set the room return to 16% of the dry signal's RMS after filtering and ducking, before summing. They enable individual stems, transient protection, section tonal matching, source-aware treble and 0% varispeed. They preserve duration and use a shared stereo timing map. The mix still receives normal peak protection unless you explicitly pass `--no-limiter`. Check drum definition, vocal clarity and the mono sum before choosing a preset.

Use a Vocal Dance mix and synchronized WAV stems with the same start time, sample rate (at least 32 kHz) and frame count. Include audible non-bass material. The tool checks sample rate and length. Confirm the musical alignment by ear. Auto must detect Vocal Dance if selected. Skipping either processing stage or requesting nonzero varispeed with a room preset raises an error.

The preset numbers refer to the listening comparisons that informed the designs. The engine measures each input directly, so a new export can differ from a saved comparison. Auditions calculate room corrections from their own excerpts. Each preset gets its own filename and a summary with `room_preset`, `room_rms_ratio` and per-stem details.

### Vocal Dance tone and treble controls (v2.7.0 / v2.7.1)

With the default settings, Vocal Dance uses the v2.6.2 whole-track tonal match and high-frequency regeneration. The CLI and local web UI offer two independent options.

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
| **`vocal-dance`** | Vocal EDM, Progressive House, Dance-Pop, Electropop, Melodic Bass | 4-way (`Vocals` + `Drums` + `Bass` + `Synth/Melodic`) | `+1.25%` | Vocals beat Synth/Keys (`+3 dB` in `2-16 kHz`) while Synths stay active |
| **`rock`** | Rock, Metal, Indie, Punk, Country, Acoustic Band | 4-way (`Vocals` + `Drums` + `Guitar` + `Bass/Rest`) | `+1.15%` | Guitar dominates mix / live-band mid-high dynamics |
| **`hiphop`** | Hip-Hop, Trap, R&B, Vocal Pop, Soul, Afrobeats, Reggaeton | 4-way (`Vocals` + `Drums` + `Bass` + `Sample/Melodic`) | `+1.10%` | Vocals + Drums dominate `2-16 kHz` (`>= +12 dB` over Synth) / punchy sub pulses |
| **`acoustic`** | Solo Piano, Jazz, Classical, Strings, Acoustic Vocal Ballads | 4-way (`Vocals` + `Keys/Strings` + `Acoustic` + `Bass/Perc`) | `0.0%` | Drums + Synth quiet or minimal `<120 Hz` sub energy |

Detailed per-profile DSP chains:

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

- Standard WAV mastering uses `ffmpeg ebur128` when available. Without FFmpeg, or with `--python-lufs`, it uses the built-in Python loudness and true-peak meter. The separate comparison command requires FFmpeg.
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

What it does **not** touch: lyrics, vocal pronunciation, songwriting, or arrangement. And it does not guarantee any particular score on third-party AI detectors (SubmitHub, Deezer, IRCAM, etc.), since those inspect deeper neural features beyond surface audio artifacts.

## Why the DSP chain is built this way

Earlier attempts using FluidSynth stem swaps, STFT sinusoidal peak tracking (`SMS`), random-phase resynthesis, raw room early reflections, or independent L/R time warping all caused audible problems: watery "MP3 birdie" artifacts on quiet intros, dull treble, or stereo flanging.

To avoid those issues, the script splits the work into two parts:

1. **Optional stem re-amp (if you have stems).** In `electronic` mode, it finds correlated bleed stems (`r > 0.35`), shields vocals with a `1.4x` weight, and runs an 87.5%-overlap additive 2-way Wiener split (`original == target_stem + backing` to `~1e-16` error, sub-90 Hz protected) with 8x Class-A warmth and Lanczos-6 BBD chorus. In `vocal-dance`, `rock`, `hiphop`, and `acoustic` modes, it runs an exact 4-way additive Wiener partition with energy-adaptive per-stem drive scaling (`0.80x` to `1.18x`) so every dominant stem gets dedicated 8x-oversampled studio processing while keeping sub-bass clean.
2. **Full-mix pass without STFT framing.** The full mix goes through a 4097-tap Blackman-windowed linear-phase FIR to cut stationary comb peaks, 8x-oversampled envelope-gated harmonic air regeneration (gated to zero in quiet gaps), a flat-magnitude 2nd-order allpass cascade, slow tonal drift, stereo-linked Lanczos-8 micro-timing variation (identical L/R read pointers so there is no flanging), elliptical sub-bass mono tightening + M/S width bloom, light 8x M/S Class-A bus saturation above 100 to 120 Hz, and console crosstalk.

Audition and full renders target the original integrated LUFS. After gain matching, the engine checks for peaks between samples. At `-1.2 dBTP` or higher it applies an oversampled soft-knee ceiling, then rechecks the processed signal to keep it at or below `-1.0 dBTP`. Peak safety takes priority if matching loudness would exceed the limit. Use `--no-limiter` to bypass bus compression and true-peak limiting for downstream mastering. This mode retains gain-only sample headroom protection at `-0.5 dBFS`.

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
