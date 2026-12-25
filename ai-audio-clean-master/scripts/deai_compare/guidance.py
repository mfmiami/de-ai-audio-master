"""Listening suggestions from measured changes, independent of rendering."""
import math

# Negative/positive descriptions are for the signed highlight, never the absolute P90.
GUIDES = {
    "drums": ("Drum impact", "Listen for a softer kick or snare.", "Listen for an overly sharp attack."),
    "vocals": ("Vocal detail", "Check whether consonants still come through.", "Check for sharp S sounds and brittle breaths."),
    "tone": ("Tonal balance", "Check whether the mix sounds darker.", "Check for harsh cymbals or high notes."),
    "width": ("Stereo width", "Check whether the stereo image narrows.", "Check for parts moving too far out to the sides."),
}


def _enough(kind, measure):
    minimum = 3 if kind in ("drums", "vocals") else 6
    return (measure.get("count", 0) >= minimum and measure.get("db") is not None
            and math.isfinite(measure["db"]))


def recommend(metrics, peer=None, offset=0):
    quality = metrics["quality"]
    rows = []
    for kind, (name, down, up) in GUIDES.items():
        measure = quality["metrics"][kind]
        cue = next((c for c in quality["highlights"] if c["kind"] == kind and
                    math.isfinite(c["time"]) and math.isfinite(c["db"])), None)
        row = dict(kind=kind, label=name, count=measure["count"], db=measure["db"])
        if not _enough(kind, measure):
            row.update(status="limited", tip="Too little active signal for a reliable comparison.")
        elif not cue:
            row.update(status="below_marker", tip="No change above the highlight threshold.")
        else:
            row.update(status="review", tip=up if cue["db"] > 0 else down, signed_db=cue["db"],
                       time=cue["time"], song_seconds=round(offset + cue["time"], 6))
        if peer and _enough(kind, measure):
            other = peer["quality"]["metrics"][kind]
            if _enough(kind, other) and abs(measure["db"] - other["db"]) >= .05 - 1e-10:
                row.update(peer_db=other["db"], closer="peer" if other["db"] < measure["db"] else "current")
        rows.append(row)
    ranked = [r for r in rows if r["status"] == "review"]
    focus = max(ranked, key=lambda r: (abs(r.get("peer_db", r["db"]) - r["db"]), r["db"]), default=None)
    # Partial reports can still guide listening, but cannot establish peak safety.
    peak = metrics.get("peak8")
    safety = (metrics.get("clips") != 0 or peak is None or not math.isfinite(peak)
              or max(peak, metrics.get("dbtp", peak)) > 0)
    return dict(safety_warning=safety, focus=focus, rows=rows)
