"""CLI runner for Milestone U7a: Spin-1 Polarization, 3D Quantum Eraser, HOM & Bell/CHSH."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from helix_percolation.unified_polarization_eraser_bell import run_u7a_polarization_bell_suite
from helix_percolation.unified_polarization_viz import (
    render_u7a_eraser_3col_and_malus_png,
    render_u7a_hom_and_bell_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    report = run_u7a_polarization_bell_suite()
    json_path = REPO_ROOT / "data" / "unified_u7a_polarization_bell_results.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    img1 = REPO_ROOT / "docs" / "images" / "unified_u7a_eraser_3col_and_malus.png"
    img2 = REPO_ROOT / "docs" / "images" / "unified_u7a_hom_and_bell_chsh.png"
    render_u7a_eraser_3col_and_malus_png(img1, report)
    render_u7a_hom_and_bell_png(img2, report)

    print(f"Milestone U7a Suite — elapsed {report['elapsed_s']:.2f}s")
    for name, ok in report["gates"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"ALL_PASSED = {report['all_passed']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
