"""Keep the beta checkout command and imports working with the released code."""
from pathlib import Path

from deai_master import _engine as dsp

__path__ = [str(Path(__file__).resolve().parents[2] / "ai-audio-clean-master"
                / "scripts" / "deai_compare")]
