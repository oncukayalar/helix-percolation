"""Run the full Unified Holographic Percolation 13-gate + Stages 1-3 suite and render visuals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from helix_percolation.unified_holographic_percolation import run_unified_benchmark_suite
from helix_percolation.unified_holographic_viz import (
    render_unified_3col_comparison_png,
    render_unified_rules_and_geometry_png,
    render_unified_slide_and_multihop_gif,
    render_unified_sparsity_and_airy_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Reduced resolution smoke run.")
    parser.add_argument("--no-viz", action="store_true", help="Skip Pillow PNG/GIF rendering.")
    args = parser.parse_args()

    suite = run_unified_benchmark_suite(fast=args.fast)
    if not args.no_viz:
        img_dir = REPO_ROOT / "docs" / "images"
        render_unified_rules_and_geometry_png(img_dir / "unified_holographic_rules_and_geometry.png", suite)
        render_unified_3col_comparison_png(img_dir / "unified_holographic_3col_comparison.png", suite)
        render_unified_sparsity_and_airy_png(img_dir / "unified_holographic_sparsity_and_airy.png", suite)
        render_unified_slide_and_multihop_gif(img_dir / "unified_holographic_slide_and_multihop_anim.gif", suite)

    out_json = REPO_ROOT / "data" / "unified_holographic_percolation_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(_strip_private(suite), indent=2), encoding="utf-8")

    print(f"Unified Holographic Percolation (fast={args.fast}) — elapsed {suite['elapsed_s']:.2f}s")
    for name, ok in suite["gates"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"ALL_PASSED = {suite['all_passed']}")
    return 0 if suite["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
