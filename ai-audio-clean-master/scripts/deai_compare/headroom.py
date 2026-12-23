"""Linked gain and true-peak checks shared by stem previews and exports."""
import math

import numpy as np

from . import common, dsp

MAX_LOUDNESS_ERROR = .05
FINAL_LIMIT = -1.
PROTECTED_CEILING = -1.1


def measure(y):
    """Measure the decoded samples, including the last partial block."""
    if not np.isfinite(y).all():
        raise ValueError("Non-finite audio in the render")
    stats = common.meter(y)
    stats["peak8"] = dsp._true_peak_db(y, 8)
    stats["clips"] = int(np.count_nonzero((y <= -1.) | (y >= 1. - 2**-23)))
    if not all(math.isfinite(stats[key]) for key in ("lufs", "peak8", "dbtp")):
        raise ValueError("Invalid render measurements")
    if stats["clips"]:
        raise ValueError("Clipped samples in the render")
    return stats


def check_level(stats, target):
    if not math.isfinite(target) or abs(stats["lufs"] - target) > MAX_LOUDNESS_ERROR:
        raise ValueError(f"Render failed the loudness check at {stats['lufs']:.3f} LUFS "
                         f"for a {target:.3f} LUFS target")


def finish(y, stats, *, target, restore_db=0., working_db=0., source_peak=None):
    """Return to the original level only as far as both peak meters allow.

    The normal path returns the very same PCM array. Never modify a cached
    print, since a different comparison may still need the unadjusted base.
    """
    peak = max(stats["peak8"], stats["dbtp"])
    if not working_db and peak <= FINAL_LIMIT:
        return y, stats
    gain = min(restore_db, PROTECTED_CEILING - .001 - peak)
    # One constant stereo gain, followed by the same deterministic TPDF
    # conversion as in the browser. Keep intentional zero endpoints exact.
    out = common.printed(y * common.amp(gain), 4217)
    for index in (0, -1):
        if not np.any(y[index]):
            out[index] = 0.
    final = measure(out)
    check_level(final, target + gain)
    if final["peak8"] > PROTECTED_CEILING or final["dbtp"] > FINAL_LIMIT:
        raise ValueError("Peak protection could not produce a safe 24-bit export")
    final["headroom"] = dict(working_gain_db=working_db, context_peak_dbtp=source_peak,
                             gain_db=gain - restore_db, projected_peak_dbtp=peak + restore_db,
                             target_lufs=target + gain, ceiling_dbtp=PROTECTED_CEILING)
    return out, final


def matched_reference(x, stats):
    """Compare at the same gain so a level trim cannot masquerade as a tonal change."""
    gain = stats.get("headroom", {}).get("gain_db", 0.)
    return x * common.amp(gain) if gain else x
