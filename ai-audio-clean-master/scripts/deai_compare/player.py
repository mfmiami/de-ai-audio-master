"""Static, server-free player resources shared by the three listening pages."""
from pathlib import Path


def resource(name):
    return Path(__file__).with_name(name).read_text(encoding="utf-8")


def embed(template, *, media=True):
    player = resource("playback.js")
    if media:
        player += "\n" + resource("local-media.js")
    return (template.replace("@@PLAYBACK@@", player)
            .replace("@@MODES@@", _SELECT + (_FILES if media else ""))
            .replace("@@MODE_STYLE@@", _STYLE))


_SELECT = """<div class="playbackMode">
<label>Playback <select data-playback aria-label="Playback simulation"></select></label>
<button data-mode-reset type="button" hidden>Reset to Studio</button>
<p data-mode-tip></p></div>"""

_FILES = """<div data-allow hidden>
<p data-file-note role="status"></p>
<button type="button" data-folder hidden>Choose listening folder</button>
<label class="files">Select WAVs<input type="file" accept=".wav" multiple></label>
<button type="button" data-cancel>Stay in Studio</button>
</div>"""

_STYLE = """
.playbackMode,[data-allow]{margin-top:14px;border-top:1px solid #373a52;padding-top:12px}
.playbackMode select,.files{background:#191c30;border:1px solid #545974;color:#f7f7ff;
  border-radius:10px;font:inherit;max-width:100%;cursor:pointer;padding:8px 12px;margin:3px}
.playbackMode.colored select{border-color:#67e6cd;color:#67e6cd}
[data-mode-tip],[data-file-note]{font-size:.91rem;margin:4px 0 9px}
.files{position:relative;display:inline-block;overflow:hidden;vertical-align:middle}
.files input{position:absolute;inset:0;opacity:0;width:100%;cursor:pointer}
.files:focus-within{outline:2px solid #67e6cd}
[data-allow][hidden],[data-folder][hidden],[data-mode-reset][hidden]{display:none}
"""
