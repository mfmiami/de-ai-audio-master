"""CLI entry point for the installed package and source checkout."""

if not __package__:
    # Also support running python deai_master/cli.py from a checkout.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deai_master import _engine as engine

process_track = engine.process_track
main = engine.main

if __name__ == "__main__":
    main()
