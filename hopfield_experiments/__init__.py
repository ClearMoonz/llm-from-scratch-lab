"""Independent Hopfield attention experiments reusing the existing A1 layers."""

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "assignment1-basics"))
