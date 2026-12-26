"""Offline planning estimates, independent of the audio processing settings."""
import math
import os
import shutil
import subprocess
import sys


def _memory_gb():
    try:
        return round(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9, 1)
    except (AttributeError, ValueError, OSError):
        if sys.platform == "darwin":
            try:
                return round(int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])) / 1e9, 1)
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
        return None


def estimate(seconds, stems, args):
    """Broad CPU ranges. Never imply that physical RAM is currently available."""
    cores = os.cpu_count()
    ram = _memory_gb()
    slow = 1.65 if cores and cores <= 4 else 1.2 if not cores or cores < 8 else 1.
    split = getattr(args, "split_stems", None)
    only = getattr(args, "split_only", False)
    steps = []
    limited = bool((cores and cores <= 4) or (ram and ram <= 4))

    def add(name, cost, gb):
        steps.append(dict(stage=name, seconds_range=[max(1, math.floor(cost * slow * .55)),
                                                     math.ceil(cost * slow * 2.2)],
                          working_gb=math.ceil(gb * 10) / 10))

    if only or split:
        quick = split == "quick"
        add("split-quick" if quick else "split-detailed",
            3 + seconds * (.37 if quick else .94),
            (.48 if quick else .89) + seconds * (.0038 if quick else .0046))
        stems = 4
    if not only and not getattr(args, "recommend_only", False):
        preview = getattr(args, "mode", None) == "preview"
        passages = 3 if preview and getattr(args, "preview_focus", None) == "all" else 1
        duration = min(seconds, (getattr(args, "preview_seconds", None) or 24) + 6) if preview else seconds
        takes = len(set(getattr(args, "versions", []))) or (2 if getattr(args, "compare_with", None) else 1)
        if getattr(args, "shootout", False):
            takes = 3
        extra = 1.5 if getattr(args, "detail", "off") != "off" else 1.
        add("preview" if preview else "render",
            (2 + duration * (.23 + .015 * stems)) * takes * extra * passages,
            .35 + duration * (.0075 + .00018 * stems + .0006 * (takes - 1)))
        if getattr(args, "check_preview", None):
            # A session may hold three passages per take. Comparisons read one at a time.
            add("check-preview", 3 * takes * min(seconds, 30) * .05, .48)
    ram_est = max((s["working_gb"] for s in steps), default=0.)
    cautious = limited or ram_est > (ram or 8) * .45
    return dict(cpu_count=cores, physical_ram_gb=ram, ffmpeg=bool(shutil.which("ffmpeg")),
                node=bool(shutil.which("node")), stages=steps,
                total_seconds_range=[sum(s["seconds_range"][i] for s in steps) for i in range(2)],
                suggested_split="quick" if cautious else "detailed",
                suggested_first_pass="preview" if cautious else "full",
                note="Approximate CPU time and working RAM. Excludes import, downloads and retries. "
                     "Physical RAM does not indicate free memory.")
