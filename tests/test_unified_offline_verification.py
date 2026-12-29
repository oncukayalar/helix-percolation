"""Tests for the 100% offline 4-pillar validation stack (zero Wolfram / zero cloud)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from helix_percolation.unified_offline_verification import (
    render_offline_validation_png,
    run_offline_verification_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_offline_verification_suite_and_zero_wolfram_or_matplotlib(tmp_path: Path) -> None:
    report = run_offline_verification_suite()
    assert report["all_passed"] is True, report["pillars"]
    assert report["lean4"]["sorry_count"] == 0
    assert report["lean4"]["axiom_count"] == 0
    assert report["lean4"]["theorem_count"] >= 12
    assert all(v == "unsat" for v in report["z3"]["checks"].values())
    assert report["hypothesis"]["total_examples"] >= 180
    assert report["hypothesis"]["counterexamples"] == 0
    assert report["mpmath_sympy"]["sympy_exact_identities_ok"] is True
    assert report["mpmath_sympy"]["k3b_hankel_tv"] < 0.005
    assert report["maxwell_c99"]["corr_vs_uhp"] >= 0.95
    assert report["maxwell_c99"]["subwave_pec_cutoff_ratio"] < 0.15

    png_out = tmp_path / "offline_val.png"
    render_offline_validation_png(png_out, report)
    assert png_out.exists() and png_out.stat().st_size > 10_000
    assert "matplotlib" not in sys.modules

    # Confirm zero Wolfram / cloud imports across all unified modules & verification scripts.
    for path in (
        REPO_ROOT / "src" / "helix_percolation" / "unified_helix_core.py",
        REPO_ROOT / "src" / "helix_percolation" / "unified_holographic_percolation.py",
        REPO_ROOT / "src" / "helix_percolation" / "unified_holographic_viz.py",
        REPO_ROOT / "src" / "helix_percolation" / "unified_offline_verification.py",
        REPO_ROOT / "scripts" / "run_unified_offline_verification.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert "wolfram" not in al.name.lower()
                    assert "matplotlib" not in al.name.lower()
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "wolfram" not in node.module.lower()
                assert "matplotlib" not in node.module.lower()
