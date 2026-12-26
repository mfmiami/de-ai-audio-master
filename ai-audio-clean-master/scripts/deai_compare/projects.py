"""Explicit local JSON snapshots. Never run commands or read output paths from a recipe."""
import hashlib
import json
import math
import os
from pathlib import Path

RECIPE = ("fidelity", "profile", "bpm", "detail", "compare_with", "preview_seconds",
          "preview_focus", "mode", "dashboard", "shootout", "difference", "room_preset", "target_stem",
          "oversample", "seed", "varispeed_pct", "skip_stem_reamp", "skip_mix_cleanup",
          "section_tonal_matching", "source_aware_treble", "individual_stems",
          "transient_protection", "no_limiter", "python_lufs")
EXTRAS = ("preview_start", "auto_align", "stem_role", "audition_ranges", "also_float32", "mp3")


def add_options(parser):
    group = parser.add_argument_group("Local projects and presets")
    group.add_argument("--project", metavar="JSON", help="Reopen a local project using its original mix and stems")
    group.add_argument("--preset", metavar="JSON", help="Use a saved settings recipe with the given inputs")
    group.add_argument("--save-project", metavar="JSON", help="Save settings and source references after a successful run")
    group.add_argument("--save-preset", metavar="JSON", help="Save reusable settings without song filenames")


def _digest(path):
    if not path.is_file() or path.suffix.lower() not in (".wav", ".zip"):
        raise ValueError("Choose local WAVs or a ZIP of matching stems.")
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _signature(mix, parts):
    def files():
        if parts:
            folder = Path(parts)
            if folder.is_file():
                yield folder
            else:
                yield from sorted(p for p in folder.iterdir() if p.is_file() and
                                  not p.name.startswith(".") and p.suffix.lower() == ".wav")
    return dict(mix=_digest(Path(mix)), stems={p.name: _digest(p) for p in files()})


def _path(base, value):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("Invalid local source path")
    return str((base / value).resolve())


def _read(file, kind):
    path = Path(file).resolve()
    with path.open("rb") as inp:
        content = inp.read(256 * 1024 + 1)
    if len(content) > 256 * 1024:
        raise ValueError("Project or preset is too large")
    try:
        doc = json.loads(content)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Expected a DeAI Audio CLI JSON file") from exc
    if (not isinstance(doc, dict) or doc.get("format") != "deai-cli-" + kind + "-1"
            or not isinstance(doc.get("settings"), dict)):
        raise ValueError("Choose a DeAI Audio CLI " + kind + " file")
    return path.parent, doc


def parse(parser, argv):
    # Apply only recognized audio settings. Explicit user arguments win.
    first = parser.parse_args(argv)
    if not (first.project or first.preset):
        return first
    defaults = {}
    actions = {a.dest: a for a in reversed(parser._actions)}
    explicit = {a.dest for a in parser._actions for opt in a.option_strings
                if any(token.split("=", 1)[0] == opt for token in argv)}
    if first.project and first.preset:
        raise ValueError("Choose one of --project and --preset.")
    kind = "project" if first.project else "preset"
    base, doc = _read(first.project or first.preset, kind)
    allowed = RECIPE + (EXTRAS if first.project else ())
    for key, value in doc["settings"].items():
        if key not in allowed:
            raise ValueError("Unsupported project setting " + key)
        action = actions[key]
        if key == "stem_role":
            valid = isinstance(value, list) and all(isinstance(x, str) for x in value)
        elif isinstance(action.default, bool):
            valid = isinstance(value, bool)
        elif action.type is float:
            valid = type(value) in (int, float) and math.isfinite(value)
        elif action.type is int:
            valid = type(value) is int
        else:
            valid = isinstance(value, str)
        if not valid or (action.choices and value not in action.choices):
            raise ValueError("Invalid project setting " + key)
        if key not in explicit:
            defaults[key] = value
    if first.project:
        mix = first.input or _path(base, doc.get("mix"))
        parts = first.stems_dir or first.stems_zip
        if not parts and doc.get("stems"):
            parts = _path(base, doc["stems"])
        if not Path(mix).is_file() or _signature(mix, parts) != doc.get("signature"):
            raise ValueError("Project audio has changed. Relink the original files or start a new project.")
        defaults["input"] = mix
        if not first.stems_zip:
            defaults["stems_dir"] = parts
    if first.check_preview is not None and first.mode is None:
        first.mode = "full"
        defaults.pop("mode", None)
    if first.mode in ("full", "audition") or first.inspect_stems or first.recommend_only:
        defaults.pop("shootout", None)
    if first.check_preview is not None and "fidelity" in explicit:
        # Promote one chosen take from a saved pair unless B was explicitly requested.
        defaults.pop("compare_with", None)
        if "detail" not in explicit and first.fidelity != doc["settings"].get("fidelity"):
            defaults.pop("detail", None)
        defaults.pop("profile", None)
    if first.inspect_stems or first.recommend_only:
        for key in ("mode", "compare_with", "preview_focus", "preview_seconds", "preview_start",
                    "dashboard", "difference", "mp3", "also_float32"):
            defaults.pop(key, None)
    if first.shootout:
        for key in ("profile", "fidelity", "detail", "compare_with", "difference"):
            defaults.pop(key, None)
    if first.mode is None and (first.shootout or first.preview_focus or first.preview_start is not None or first.preview_seconds):
        defaults["mode"] = "preview"
    if first.mode == "full" and doc["settings"].get("mode") == "preview":
        # Keep the listening preset resolver when promoting even a single preview.
        defaults["dashboard"] = True
    if first.mode == "preview" or defaults.get("mode") == "preview":
        for key in ("mp3", "also_float32"):
            defaults.pop(key, None)
    if first.mode in ("full", "audition"):
        for key in ("preview_focus", "preview_seconds", "preview_start"):
            defaults.pop(key, None)
    if first.preview_start is not None:
        defaults.pop("preview_focus", None)
    if first.preview_focus:
        defaults.pop("preview_start", None)
    for key, value in defaults.items():
        setattr(first, key, value)
    return first


def check_save(args):
    paths = [Path(p).resolve() for p in (args.save_project, args.save_preset) if p]
    if not paths:
        return
    if args.preflight or args.recommend_only or args.split_only or args.inspect_stems or Path(args.input).is_dir():
        raise ValueError("Save projects and presets with a single-song audition, preview or full render.")
    if len(set(paths)) != len(paths) or any(p.suffix.lower() != ".json" or p.exists() for p in paths):
        raise ValueError("Use a distinct new .json file for each save. Existing files are never overwritten.")


def save(args, mix, parts, info):
    for kind, dest in (("project", args.save_project), ("preset", args.save_preset)):
        if not dest:
            continue
        path = Path(dest).resolve()
        fields = RECIPE + (EXTRAS if kind == "project" else ())
        settings = {k: getattr(args, k) for k in fields if getattr(args, k) is not None}
        doc = dict(format="deai-cli-" + kind + "-1", settings=settings)
        if kind == "project":
            doc.update(mix=os.path.relpath(mix, path.parent),
                       stems=os.path.relpath(parts, path.parent) if parts else None,
                       signature=_signature(mix, parts), corrections=(info or {}).get("corrections", []))
        data = json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            out.write(data)
        print(f"Saved {kind} at {path}")
