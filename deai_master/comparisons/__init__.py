"""Use the portable package in a source checkout. Wheels include it directly."""
from pathlib import Path

from .. import _engine as dsp

__path__ = [str(Path(__file__).resolve().parents[2] / "ai-audio-clean-master"
                / "scripts" / "deai_compare")]
