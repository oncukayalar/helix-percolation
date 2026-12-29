"""Run Milestone U7c suite, save JSON, and render pure-Pillow publication figures."""

from __future__ import annotations

import json
from pathlib import Path

from helix_percolation.unified_waveguide_percolation import run_u7c_waveguide_percolation_suite
from helix_percolation.unified_waveguide_percolation_viz import (
    render_u7c_percolation_3col_and_coherence_png,
    render_u7c_waveguide_cutoff_and_scorecard_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = REPO_ROOT / "data" / "unified_u7c_waveguide_percolation_results.json"
OUT_PNG_1 = REPO_ROOT / "docs" / "images" / "unified_u7c_percolation_3col_and_coherence.png"
OUT_PNG_2 = REPO_ROOT / "docs" / "images" / "unified_u7c_waveguide_cutoff_and_scorecard.png"


def main() -> None:
    report = run_u7c_waveguide_percolation_suite()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    render_u7c_percolation_3col_and_coherence_png(OUT_PNG_1, report)
    render_u7c_waveguide_cutoff_and_scorecard_png(OUT_PNG_2, report)
    passed_cnt = sum(1 for v in report["gates"].values() if v)
    print(f"Milestone U7c: {passed_cnt}/{len(report['gates'])} gates passed in {report['elapsed_s']:.2f} s")
    for k, v in report["gates"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")


if __name__ == "__main__":
    main()
