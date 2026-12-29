#!/usr/bin/env python3
"""Offline summary runner for stored benchmark artifacts and Lean 4 theorem inventory."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FORMAL_DIR = REPO_ROOT / "formal"
DATA_DIR = REPO_ROOT / "data"


def main() -> int:
    lean_files = sorted(FORMAL_DIR.glob("*.lean"))
    total_theorems = 0
    print("=== Formal Lean 4 Inventory ===")
    for lf in lean_files:
        text = lf.read_text(encoding="utf-8")
        count = len(re.findall(r"^theorem\s+[A-Za-z0-9_']+", text, flags=re.MULTILINE))
        total_theorems += count
        print(f"  {lf.name}: {count} public theorems")
    print(f"  TOTAL: {total_theorems} public theorems across {len(lean_files)} Lean files")

    print("\n=== Stored Benchmark Gate Summaries ===")
    unified_checks = [
        ("unified_holographic_percolation_results.json", "all_passed"),
        ("unified_offline_verification_results.json", "all_passed"),
        ("unified_u7a_polarization_bell_results.json", "all_passed"),
        ("unified_u7b_emergent_gravity_results.json", "all_passed"),
        ("unified_u7c_waveguide_percolation_results.json", "all_passed"),
        ("unified_u8_capstone_results.json", "all_passed"),
    ]
    all_ok = True
    for fname, key in unified_checks:
        path = DATA_DIR / fname
        payload = json.loads(path.read_text(encoding="utf-8"))
        ok = bool(payload.get(key))
        all_ok = all_ok and ok
        print(f"  {fname}: {key}={ok}")

    holo_files = sorted(DATA_DIR.glob("holographic_*.json"))
    for hf in holo_files:
        exists = hf.exists() and hf.stat().st_size > 0
        all_ok = all_ok and exists
        print(f"  {hf.name}: present={exists} ({hf.stat().st_size} bytes)")

    return 0 if all_ok and total_theorems == 90 else 1


if __name__ == "__main__":
    raise SystemExit(main())
