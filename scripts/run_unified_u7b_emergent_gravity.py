"""Runner for Milestone U7b: Emergent 26-Node Hollow-Shell Sparse-CSR Gravity."""

from __future__ import annotations

import json
from pathlib import Path

from helix_percolation.unified_emergent_gravity import run_u7b_emergent_gravity_suite
from helix_percolation.unified_emergent_gravity_viz import (
    render_u7b_cow_3col_and_activity_png,
    render_u7b_lensing_and_shapiro_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
JSON_OUT = REPO_ROOT / "data" / "unified_u7b_emergent_gravity_results.json"
PNG_COW = REPO_ROOT / "docs" / "images" / "unified_u7b_cow_3col_and_activity.png"
PNG_LENS = REPO_ROOT / "docs" / "images" / "unified_u7b_lensing_and_shapiro.png"


def main() -> None:
    report = run_u7b_emergent_gravity_suite()
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_u7b_cow_3col_and_activity_png(PNG_COW, report)
    render_u7b_lensing_and_shapiro_png(PNG_LENS, report)
    print(f"Milestone U7b complete in {report['elapsed_s']:.2f}s | all_passed={report['all_passed']}")
    for k, v in report["gates"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")


if __name__ == "__main__":
    main()
