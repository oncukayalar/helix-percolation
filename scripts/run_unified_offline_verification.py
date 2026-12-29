"""CLI runner for the 100% offline 4-pillar validation suite (zero Wolfram / zero cloud)."""

from __future__ import annotations

import json
from pathlib import Path

from helix_percolation.unified_offline_verification import (
    render_offline_validation_png,
    run_offline_verification_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    report = run_offline_verification_suite()
    data_out = REPO_ROOT / "data" / "unified_offline_verification_results.json"
    img_out = REPO_ROOT / "docs" / "images" / "unified_offline_validation_suite.png"
    data_out.parent.mkdir(parents=True, exist_ok=True)
    data_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_offline_validation_png(img_out, report)

    print(f"100% Offline Validation Suite — elapsed {report['elapsed_s']:.2f}s")
    for k, v in report["pillars"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"ALL_PASSED = {report['all_passed']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
