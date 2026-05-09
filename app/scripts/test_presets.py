"""Development A/B preset test entry point.

Runs a safe sequential comparison against bicubic resize and writes a report.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.preset_ab_test import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
