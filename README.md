# helix-percolation

**Preprint:** [doi:10.5281/zenodo.25764573](https://doi.org/10.5281/zenodo.25764573) · **Software & Proofs Archive:** [doi:10.5281/zenodo.25764451](https://doi.org/10.5281/zenodo.25764451) · **Visual Guide:** [docs/visual_paper_guide.md](docs/visual_paper_guide.md)

Most simulations of light fill empty 3D space with grids of floating-point numbers and smooth sine waves. Yet real light arrives as indivisible photons, one click at a time, and the holographic principle suggests that the information inside a 3D region lives on its enclosing 2D surface rather than its empty volume.

This project explores how much of massless optics and weak-field gravity survives when those two clues are taken literally. Everything runs in exact whole-number arithmetic on hollow 2D boundary shells, with zero floating-point math, zero Fourier transforms, and strict one-in, one-out photon conservation (Rule #0). Opening a second identical slit doubles total detected light to 2.0000× by steering photons out of 0× dark valleys into 4× bright peaks, without deleting particles or rescaling peaks.

![Three-column photon paths from source through slits A and B to the detector screen](docs/images/anim_3col_slit_paths.gif)

## Holography and the Minimal Hollow 3×3×3 Brick

Compare a solid cube of edge length L with its six outer faces (surface area 6L²). Below L = 6, the outer skin outnumbers the cells inside; at L = 6, skin and volume tie exactly (216 = 216). Above L = 6, filling empty space becomes wasteful.

Walls, masks, and obstacles in this repository are built from non-overlapping hollow 3×3×3 bricks: 26 outer shell cells sealing 1 unallocated core cell and exposing 54 surface tiles. Empty space between boundaries allocates zero voxels, because photons cross the void along direct straight-line chords. At box size 1,024, a dense 3D grid needs 1.07 billion cells, while hollow shells occupy 3.03 million cells (6.01 MB static memory) and keep runtime flat when the empty gap widens eightfold (99.9 vs. 101.9 µs). Flex tests on dented spheres and origami hinges confirm that pairing 2D skin distances with adjacent tile fold angles reconstructs 3D chords bit-identically with zero interior cells.

![Architecture overview: hollow 3x3x3 bricks, 64-tick integer circle, Keep-and-Slide routing, and multi-hop 3D shells](docs/images/unified_holographic_rules_and_geometry.png)

![Dented sphere and folding origami hinge showing 2D boundary fold angles reconstructing 3D chords](docs/images/holographic_m6_isometric_flex_anim.gif)

## Whole-Number Phase and Minimal Photon Rerouting

Positive path counts alone cannot produce dark zeros below single-slit brightness (Theorem 1). Even an exact 60-tick reducer cancelling opposite pairs, triangles, and pentagons runs into seven unwanted Galois twin frequencies, pinching three-slit zeros 7.5× too narrow and pushing third-order Sorkin interference to κ₃ = 0.3315. Spinning a 64-tick whole-number clock hand (P, Q) on the exact integer circle P² + Q² = 717,777,104,200 (within 0.09° of uniform spacing) breaks that twin symmetry and clears every multi-slit and 3D diffraction check, rendering 10,000,000 photons into 512 × 512 circular Airy rings in 0.54 s.

Exact conservation also pins down how many individual photons have to move when a second slit opens. Keep-and-Slide retains every photon that already fits in its single-slit bin (68.76% stay put) and shifts only 31.24% (approaching 1/π) by an average of 0.36 fringe spacing. Static 1D non-crossing Bohmian streamlines instead trap photons behind a midline wall, forcing 56.44% rearrangement and shifting 43.60% of photons even when interference vanishes.

```mermaid
flowchart LR
    Bricks["Hollow 3×3×3 Bricks (empty void = 0 cells)"] --> Chord["Straight-Line Chord (integer sqrt)"]
    Chord --> Clock["64-Tick Whole-Number Clock Hand"]
    Clock --> Hamilton["Exact Hamilton Quota Rounding"]
    Hamilton --> Router["Keep-and-Slide Router (0 deleted)"]
```

![64-tick whole-number clock hand and head-to-tail two-slit addition](docs/images/anim_64tick_clock.gif)

![31.24% minimal Keep-and-Slide photon shift and three-slit zero progression](docs/images/holographic_m5_minimal_slide_anim.gif)

![10,000,000 conserved photons forming 512x512 circular Airy diffraction rings](docs/images/holographic_stage3_airy_buildup.gif)

## Emergent 1/r Gravity, Quantum Optics, and Disorder

- **Emergent 1/r gravity on porous graphs:** Surrounding one hollow 26-node 3×3×3 source brick with local integer neighbor averaging and gentle outer-rim drainage produces a steady 1/r potential with zero prescribed inverse-distance formula (slope −0.985 full). Deleting 20% to 30% of vacuum sites leaves the network well above the 31.16% 3D cubic site-percolation threshold, so neighbor waves detour hop-by-hop along surviving lattice bonds around the missing holes (−1.082 and −1.095) and bend light by Einstein's full 2× General Relativity factor (1× space stretch plus 1× clock delay = 1.9971×; Shapiro group delay 1.9975×).

- **Two-handed spin-1 quantum optics:** Giving each photon two integer clock hands (H, V) reproduces broadband Hong–Ou–Mandel two-photon bunching (0.000 coincidence dip), complementary ±45° quantum erasure, and Bell–CHSH nonlocality at S = 478/169 ≈ 2.82840 with 100% pair detection, excluding hidden-variable models that rely on dropping 38.8% of pairs.

- **Aperture-shell bond percolation and sub-wavelength waveguides:** Instead of walking densely through empty 3D space, percolation runs directly along the aperture boundary shell, where random 24-bit resistance thresholds grow each shot's coherent cluster [u_L, u_R] across slit ports and intermediate brick sites before launching straight void chords. Snapping phase bonds smoothly relaxes curved-space fringes into a classical envelope while holding flux at 2.0000× and Sorkin |κ₃| ≤ 0.00471 (< 0.005). Narrow slits cut into thick 0.75 λ walls (< 0.50 λ) reflect 99.998% of parallel electric fields into the reflected ledger, operating as a 43,691× wire-grid polarizer checked against standalone C99 Maxwell FDTD simulations.

![Porous 3D gravity network routing causal neighbor waves around 25% missing nodes to relax into 1/r and bend light by 2x](docs/images/anim_emergent_gravity_relaxation.gif)

![Two-photon Hong-Ou-Mandel coalescence and 3-phase quantum eraser complementarity](docs/images/anim_spin1_hom_eraser.gif)

![Aperture-shell bond percolation growing coherent clusters along the slit wall and firing straight void chords onto the curved 1/r screen](docs/images/anim_aperture_bond_percolation.gif)

![Curved-space phase-bond percolation decoherence and thick-slit waveguide cutoff](docs/images/anim_percolation_and_waveguide.gif)

## Verified Highlights and 100% Offline Audit Stack

Every module runs completely offline with zero Wolfram or cloud dependencies, audited by 90 sorry-free Lean 4.35.0 declarations (standard axioms only), 33 public compiled kernels (56 total njit functions) free of floating-point LLVM IR ops across the two newest cores, mutant-checked Z3 overflow proofs, deterministic Hypothesis fuzzing, 80-digit mpmath integrals, and unclamped C99 2D Yee Maxwell FDTD solvers.

| Pillar | Scope | Stored Result |
| :--- | :--- | :--- |
| Rule #0 Conservation | Strict 1-in = 1-out routing with zero rejection sampling | N_detected = N_transmitted; 2.0000× double-slit area; 31.24% minimal slide |
| Phase Rigidity & Airy | Tournament, Galois obstruction, and 512 × 512 pinhole | 64-tick clock κ₃ = 0.0023 vs. 0.3315 cyclotomic; Airy ring 1 = 1.747% |
| Sparse 3D Shells | Hollow 3×3×3 bricks with void chords (L/6 law) | 1,024³ box in 6.01 MB static; Arago–Poisson 0.832 vs. 0.841 exact |
| Spin-1, HOM & Bell | Polarization PBS, quantum eraser, HOM, and CHSH | Malus R² = 1.000000; 0.000 HOM dip; S = 478/169 at 100% efficiency |
| Emergent Shell Gravity | 26-node hollow brick with local Robin boundary | 1/r slope −0.985 (−1.082 at 20% vacant); 1.9971× bend; 1.9975× Shapiro |
| Curved Percolation | Live bond breaking on the stationary 1/r midplane | 2.0000× locked; visibility 0.957 → 0.005; \|κ₃\| ≤ 0.00471 |
| Thick Waveguides & Pores | 0.75 λ parallel-plate slits and 3D TE₁₁ circular pores | 43,691× polarizer (C99 FDTD 384,238×); RCP purity 99.86% |
| Offline Formal Stack | Lean 4.35.0, Z3 SMT, Hypothesis, mpmath, C99 FDTD | 90 sorry-free Lean proofs; 33 public / 56 total zero-float IR kernels |

![Four-pillar offline verification suite: Lean 4, Z3 SMT, Hypothesis, 80-digit mpmath, and C99 Yee Maxwell FDTD](docs/images/unified_offline_validation_suite.png)

## Quickstart (100% Offline)

Install dependencies with uv (Python 3.12 or 3.13, optional local Lean 4.35.0 and gcc for full formal and C99 Maxwell checks):

```bash
uv sync --extra dev
uv run ruff check src tests scripts
uv run pytest -q
uv run python scripts/run_all_verifications.py
```

The standalone verifier checks Lean 4 automatically via PATH or ~/.local/bin/lean.

## Where to Read Next and Repository Layout

- **Plain-language visual walkthrough of Paper I (11 animations, 9 plots/boards, 7 diagrams):** [docs/visual_paper_guide.md](docs/visual_paper_guide.md)
- **Full academic manuscript and 600-DPI figures (20 pages, 40 references):** [Zenodo Preprint (10.5281/zenodo.25764573)](https://doi.org/10.5281/zenodo.25764573), [paper/main.pdf](paper/main.pdf), [paper/main.tex](paper/main.tex), and [paper/make_arxiv_figures.py](paper/make_arxiv_figures.py)

| Path | Contents |
| :--- | :--- |
| src/helix_percolation/ | 5 pure-integer Numba cores plus 20 simulation, verification, and Pillow visualization modules |
| formal/ | 5 Lean 4.35.0 proof files (90 public theorems) and standalone C99 2D TM_z and dual-polarization Yee Maxwell FDTD referees |
| scripts/ | Reproducible benchmark runners, [scripts/make_visual_guide_anims.py](scripts/make_visual_guide_anims.py), and [scripts/run_all_verifications.py](scripts/run_all_verifications.py) |
| tests/ | 10 pytest suites covering 58 standalone checks including AST v3 and zero-float LLVM IR verification |
| data/ | 10 stored JSON benchmark artifacts for Milestones 1 through 6 and U1 through U8 |
| docs/ | Technical reports, [docs/visual_paper_guide.md](docs/visual_paper_guide.md), [docs/unified_holographic_percolation_report.md](docs/unified_holographic_percolation_report.md), and 33 Pillow PNG/GIF figures |
| paper/ | Paper I manuscript ([paper/main.tex](paper/main.tex), [paper/references.bib](paper/references.bib), [paper/main.pdf](paper/main.pdf)) and publication figure script |

Additional deep-dive reports: [docs/holographic_stage0_trilemma_and_tournament.md](docs/holographic_stage0_trilemma_and_tournament.md), [docs/holographic_optical_scaling_stages_1_to_3.md](docs/holographic_optical_scaling_stages_1_to_3.md), [docs/two_branch_duality_and_milestone5_audit.md](docs/two_branch_duality_and_milestone5_audit.md), and [docs/holographic_2d_surface_phase_and_guard_gates.md](docs/holographic_2d_surface_phase_and_guard_gates.md).

Released under the [MIT License](LICENSE). Preprint published at [10.5281/zenodo.25764573](https://doi.org/10.5281/zenodo.25764573) and software archived at [10.5281/zenodo.25764451](https://doi.org/10.5281/zenodo.25764451), with citation metadata in [CITATION.cff](CITATION.cff).
