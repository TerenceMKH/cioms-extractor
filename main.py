"""Unified entry point: launches GUI when run without arguments, or CLI when flags are given."""

from __future__ import annotations

import multiprocessing
import sys


def main() -> int:
    # Required for PyInstaller frozen executables on Windows
    multiprocessing.freeze_support()

    if len(sys.argv) > 1:
        from cioms_extractor.cli import run_cli

        return run_cli(sys.argv[1:])

    from cioms_extractor.gui import launch_gui

    launch_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
