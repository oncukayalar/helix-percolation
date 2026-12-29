# Holographic 2D-Boundary Optical Scaling (Stages 1–3) & `512 × 512` 3D Airy Rings

> [!IMPORTANT]
> **Plain-English Headline:** Running directly on the exact `int64` Euclidean chord-histogram router (**zero 3D bulk grid, zero PDEs, zero complex floats, zero deleted photons**), labelled Category-(ii) **`CBR-ROTOR`** (`det(Ψ, JΨ)`) hits **all four real-life photon optics targets** in **`13.95 s` total on CPU** (including full `10M`-photon rendering and 4-diameter fixed-unit `1/D` sweep) — delivering **`512 × 512` 3D circular-pinhole Airy rings (`10,000,000` conserved photons, `ring1 = 1.76%` vs. Bessel `1.75%`, `ring2 = 0.43%` vs. `0.42%`, `CV = 0.21%`)**, fixed-unit **`1/D = -1.0024`**, 32-sector sunflower isotropy (**`1.41%` vs. Cartesian `18.14%`** for `MATCH2`), and rotating square-aperture spikes (`21.38× → 0.05×`). Meanwhile, **`CBR-MATCH2`** and **`Polytope Vernier Fold`** separate cleanly on side-lobe heights, flat-top shape, and ring contrast.

---

## 1. Static Companion Diagram & `512 × 512` Airy Build-Up (Paired)

![Rules and geometry for 3D circular pinhole projection onto a 2D holographic boundary](images/holographic_scaling_rules_and_geometry.png)

*Static companion diagram: Fibonacci-sunflower boundary sampling avoids grid staircases inside the circular aperture, while exact `int64` Euclidean chords `isqrt(dx² + dy² + L²)` project directly to the `512 × 512` screen with zero 3D bulk cells.*

![Progressive 512x512 2D pinhole photon build-up from N=100 to 10,000,000](images/holographic_stage3_airy_buildup.gif)

*Animated build-up comparing `CBR-ROTOR` (left, `1.76%` Airy ring, `0.001%` dark minimum) against `CBR-MATCH2` (right, `3.34%` ring, `0.36%` filled-in minimum) from `N = 100` to `10,000,000` conserved photons (`0` deleted).*

---

## 2. Stages 1–2: Young `d/L`, Missing `m = ±3`, Single-Slit `1/a` `sinc²` & Fresnel `N_F`

![Stages 1 and 2 real-optics scaling laws and two-way Fresnel U-waist collapse](images/holographic_stage1_stage2_scaling.png)

| Benchmark | Real-Optics Target | `CBR-ROTOR` *(Cat. ii)* | `CBR-MATCH2` *(Borderline)* | `Polytope Vernier Fold` |
| :--- | :---: | :---: | :---: | :---: |
| **1A. Young `d`-sweep** (`d = 6..24`, non-circular raw-`x` FFT) | `-1.000` | **`-1.0038`** (`R² = 0.99998`) | `-1.0010` (`R² = 1.00000`) | `-0.9967` (`R² = 0.99997`) |
| **1B. Young `L`-sweep** (`L = 150..600`, non-circular raw-`x` FFT) | `+1.000` | **`+0.9779`** (`R² = 0.99995`) | `+0.9770` (`R² = 0.99997`) | `+0.9998` (`R² = 0.99999`) |
| **1C. Missing order `m = ±3`** (`d/a = 3`, `2.000×` locked 3-col) | `< 2.0%` | **`0.11%`** | `0.38%` | — |
| **2A. Single-slit `1/a` slope** (`a = 2..8`, first zero) | `-1.000` | **`-1.0445`** (`R² = 0.99907`) | `-1.0530` (`R² = 0.99863`) | `-0.9706` (`R² = 0.99995`) |
| **2A. 1st / 2nd side lobes** (`a = 6.0`) | `4.72% / 1.65%` | **`4.65% / 1.66%`** | `10.85% / 3.77%` | `0.00% / 0.00%` |
| **2A. Half-lobe `u = 0.5` flat-top check** | `40.5%` | **`42.5%`** | `91.5%` *(flat top)* | `47.3%` *(triangle)* |
| **2A. Central-lobe fraction (`|x| ≤ x₁`)** | `90.3%` | **`91.0%`** | `87.8%` | `100.0%` |
| **2B. Fresnel `N_F` U-waist minimum** | `N_F ≈ 1.9` | **`N_F = 1.9`** (`diff = 0.050`) | `N_F = 1.9` (`diff = 0.123`) | — |
| **2B. High-`N_F = 16` edge / overshoot / `N_F = 3` axis** | `~0.25 / ~1.50× / ~1.8×` | **`0.226 / 1.506× / 1.939×`** | — | — |

---

## 3. Stage 3: `512 × 512` 3D Circular-Pinhole Airy Rings (`10,000,000` Photons)

![Stage 3 512x512 3D circular-pinhole Airy rings and rotated-square isotropy control](images/holographic_stage3_512_airy_rings.png)

| Metric (`D = 32, L = 8192, λ = 1, N_a = 3,200`) | Exact Bessel Airy | `CBR-ROTOR` *(0.25 s)* | `CBR-MATCH2` *(0.27 s)* |
| :--- | :---: | :---: | :---: |
| **Rule #0 ledger (`N_tx / N_det / 0-bin hits`*)** | — | **`10,000,000 / 10,000,000 / 0`** | `10,000,000 / 10,000,000 / 0` |
| **First dark ring `r₁`** | `1.220` | **`1.213`** (`min 0.001%`) | `1.213` *(min `0.36%`)* |
| **Higher zero ratios (`r₂/r₁`, `r₃/r₁`)** | `1.831 / 2.655` | **`1.825 / 2.629`** | — |
| **1st / 2nd bright ring heights** | `1.75% / 0.42%` | **`1.76% / 0.43%`** | `3.34%` *(nearly 2× tall)* |
| **Core encircled energy (`r ≤ r₁`, same square frame)** | `88.4%` *(full plane: `83.8%`)* | **`88.33%`** | `80.75%` |
| **32-sector azimuthal CV (ring 1, sunflower)** | `0.00%` | **`0.21%`** | `0.23%` |
| **32-sector anisotropy (Sunflower vs. Cartesian)** | `0.0%` | **`0.71%` vs. `6.41%`** | **`1.41%` vs. `18.14%`** |
| **Fixed-unit `1/D` slope (`D = 16, 22, 32, 48`)** | `-1.000` | **`-1.0024`** (`R² = 1.00000`) | — |
| **Rotated-square spike control (`0° → 45°` card/diag)** | `≫ 1 → ≪ 1` | **`21.38× → 0.05×`** | — |

*\*Note: `0-bin hits` checks zero-allowance pixels; dark rings in finite-resolution `CBR-ROTOR` / `CBR-MATCH2` fields are near-zero low-quota pixels (not exact empty bins).*

---

## 4. Reproducibility & Source Files

- **Related reports:** [holographic_stage0_trilemma_and_tournament.md](holographic_stage0_trilemma_and_tournament.md)
- **Modules & script:** [holographic_optical_scaling.py](../src/helix_percolation/holographic_optical_scaling.py) · [holographic_scaling_viz.py](../src/helix_percolation/holographic_scaling_viz.py) · [run_holographic_optical_scaling.py](../scripts/run_holographic_optical_scaling.py)
- **Data & tests:** [holographic_optical_scaling_results.json](../data/holographic_optical_scaling_results.json) · [test_holographic_optical_scaling.py](../tests/test_holographic_optical_scaling.py)
- **Re-run:** `uv run python scripts/run_holographic_optical_scaling.py` (`~14.0 s` on CPU including pure-int Newton `isqrt`, `10M`-photon rendering & 4-diameter fixed-unit `1/D` sweep).
