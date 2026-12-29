# Holographic 2D-Boundary Stage-0 Tournament & The Zero-Wave Trilemma

> [!IMPORTANT]
> **Plain-English Bottom Line:** A 2D holographic boundary router (`< 10 MB` RAM, zero 3D bulk grid) solves **Rule #0 (`1-in = 1-out`, `2.000×` double-slit area, `4×` peaks, `0` deleted)** on **Photon #1** (`0a–0e`). Yet three analytic no-go theorems and a **9-model live tournament (`K1–K4`)** converge on the same boundary: **pure positive/funnel geometry fails real photon optics**, while reproducing `sinc²`, `cos²`, Sorkin `κ₃ = 0`, Young's hair, and circular 3D Airy rings forces a **2D real clock hand turning at `2πr/λ`** (`CBR-ROTOR`, zero PDE, mathematically identical to Huygens–Fresnel optics).

---

## 1. Rules, Geometry & Shot-by-Shot Build-Up (Static + Animated)

![Rules and geometry of the 2D holographic boundary funnel](images/holographic_stage0_rules_and_geometry.png)

*Static companion diagram: Rule #0 requires a measure-preserving **geometric funnel** (dark bins have zero incoming fibers) rather than a **sieve** (deleting or rejecting dark hits). Using exact `int64` `isqrt` chords from aperture points to the detector screen avoids storing any 3D bulk lattice (`< 10 MB` vs. `~34 GB` for a comparable `512² × 4096` bulk walk).*

![Shot-by-shot photon build-up from N=1 to 25 (Gate 0b) to 4,000](images/holographic_stage0_buildup_anim.gif)

*Animated build-up comparing `CBR-MATCH2` (left, flat-topped half-period zone pairing) against `CBR-ROTOR` (right, 2D real clock-hand `det(Ψ, JΨ)`) across `N = 1 → 25 (Gate 0b) → 4,000` photons with `0` deleted hits.*

---

## 2. Three Phase-Rigidity and Transport Theorems

1. **Theorem I — Positivity & Monotonicity Exclusion:**
   Write $P_{L \cup R} = P_L + P_R + C_{LR}$. Rule #0's exact `2.000×` double-slit area forces $\int C_{LR}\,dx = 0$. Carving dark points inside the single-slit envelope requires $C_{LR}(x_d) = -(P_L + P_R)(x_d) < 0$, so **the cross term must change sign**. Sign-definite weights — raw multiway merge counts (`CBR-MERGE`, floor `1/N_T`), positive polytope volumes, Amplituhedron canonical forms (which have *poles* on facets, not dark zeros), strictly positive Plücker minors $Gr_{>0}(2,n)$, positive Crofton line counts, RT mutual information ($I(A:B) \ge 0$, plus $I_3 < 0 \implies \kappa_3 \neq 0$), and Menger/Sierpiński additive shadows — cannot produce real optical fringes.
2. **Theorem II — Shot-#1 Non-Local Rerouting & Anti-Smuggling Axioms (`A1–A5`):**
   If photons entering slit $L$ ignore whether slit $R$ is open, $P_{L \cup R} \equiv P_L + P_R$. For exact Young fringes ($d \ge a$, visibility $V$), opening slit $R$ **must** reroute `TV(P_inc, P_both) ≈ V/π ≈ 31.8%` of all photons on Shot #1 (`0.3124` for `CBR-ROTOR` under a finite 4-fringe $\operatorname{sinc}^2$ envelope, vs. `0.3143` for $V/\pi$; `≥ 21.8%` from one slit with no symmetry; `41.7%` for injective point fibers; mean slide `≥ 0.101 VΔ`, peak central slide `≥ 0.159 VΔ`), and generic $N$-slit masks demand $\Omega(\sqrt{N})$ aperture influence per photon. Because 1D continuous non-crossing pushforwards are identical to inverse-CDF / Bohmian transport ($F_{\mathcal{S}}^{-1} \circ G_{\mathcal{S}}$), Stage 0 (`0a–0e`) alone cannot detect wave smuggling without anti-smuggling axioms (`A1` locality/no global table, `A2` arbitrary-mask compositionality, `A3` covariance, `A4` no hidden rotor/clock, `A5` influence probe) plus killer tests `K1–K4`.
3. **Theorem III — Fourier & $\mathrm{SO}(2)$ Clock-Hand Rigidity (plus Odd-Grating Exclusion):**
   Pairwise Sorkin ($\kappa_3 = 0$) + translation covariance + exact single-slit $\operatorname{sinc}^2$ across widths $a$ uniquely forces $P_{\mathcal{S}}(x) = c(x)\,|\int_{\mathcal{S}} e^{i\kappa x y}\,dy|^2$ for every mask, and any accumulator computing it must carry an internal rank-2 **2D real clock hand** turning at $2\pi r/\lambda$ ($|\Psi|^2 = \det(\Psi, J\Psi)$). By Lam–Leung (2000), finite $\mathbb{Z}_2$/$\mathbb{Z}_4$ (`4`-tick) clocks and antipodal pairing (`CBR-MATCH2`) cannot vanish for odd-$N$ sums — failing `3`-slit and `5`-slit grating zeros!

---

## 3. 3-Column Area-Conserved Layout & Full 9-Model Tournament Scorecard

![Stage-0 3-column locked raw-count comparison](images/holographic_stage0_3col_comparison.png)

*Standard Stage-0 geometry: `λ = 1.0`, slit width `a = 2.5`, separation `d = 10.0`, distance `L = 200.0` (`N_F = 0.03125`, Young spacing `Δx = 20.0`, single-slit zero `W = 80.0`, closed screen `[-224, +224]`, `448` bins). All three columns share a **locked raw-count y-axis** (`2,000 | 2,000 | 4,000 = 2.000× area`, dashed = `L + R`, dotted = `Alternating`, hollow red circles = `0`-count dark bins).*

All 8 strict zero-wave models pass a transitive same-module AST audit (free of `sin`, `cos`, `tan`, `exp`, `cmath`, `fft`, `rfft`, `ifft`, and `complex`, with `CBRRotorModel` verified to fail the same scan). Numbers below come from the refreshed Milestone-5-calibrated [../data/holographic_stage0_results.json](../data/holographic_stage0_results.json) (with repaired i.i.d. fresh-chamber `0b`, coarse-grid-matched `M1` null, period-checked `0a`, explicit `0d` calibration, and real-allowance Sorkin `κ₃_exact`):

| Model | Category | `0a` | `0b` | `0c` | `0d` | `0e` (`2.000×`*) | `V_MLE` | `λ_MLE` | `TV_min` (`TV_L`†) | `K1` Flip (`V_ctr`, `C_in→C_out`) | `K2` 3-Slit (`zero@1/3`, `κ₃_ex`, `pk/1`) | `K3` Hair (`shadow%`, `C_sh`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaussian-Bell (Null)** | Zero-Wave (AST) | FAIL | FAIL | FAIL | **PASS** | **PASS** | `0.004` | `0.538` | `0.010` (`0.436`) | FAIL (`0.11`, `+0.01→-0.07`) | FAIL (`0.935`, `n/a`, `2.96×`) | FAIL (`1.77%`, `-0.02`) |
| **Menger/Sierpiński 3a** | Zero-Wave (AST) | FAIL | FAIL | FAIL | **PASS** | **PASS** | `0.000` | `0.500` | `0.000` (`0.445`) | FAIL (`0.00`, `-0.26→+0.13`) | FAIL (`uncov.`, `n/a`, `0.00×`) | FAIL (`0.00%`, `0.00`) |
| **AdS/CFT RT Funnel** | Zero-Wave (AST) | FAIL‡ | **PASS** | **PASS** | **PASS** | **PASS** | `0.391` | `1.476` | `0.231` (`0.284`) | FAIL (`0.09`, `-0.12→+0.02`) | FAIL (`0.957`, `n/a`, `3.00×`) | FAIL (`20.79%`, `+0.01`) |
| **'t Hooft 2D XOR (2A)** | Zero-Wave (AST) | FAIL‡ | **PASS** | **PASS** | **PASS** | **PASS** | `1.000` | `0.933` | `0.500` (`0.663`) | FAIL (`0.30`, `-0.01→0.00`) | FAIL (`0.266`, `n/a`, `2.98×`) | FAIL (`18.12%`, `0.00`) |
| **Polytope Vernier Fold** | Zero-Wave (AST) | FAIL§ | **PASS** | **PASS** | **PASS** | **PASS** | `0.807` | `0.974` | `0.262` (`0.289`) | FAIL (`0.90`, `+0.40→+0.13`) | FAIL (`0.354`, `n/a`, `4.84×`) | FAIL (`0.81%`, `0.00`) |
| **Inv-Sq Lattice Funnel** | Zero-Wave* (Euler) | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | `0.996` | `0.982` | `0.324` (`0.568`) | FAIL (`0.10`, `+0.01→-0.08`) | **PASS** (`0.024`, `n/a`, `8.25×`) | FAIL (`0.27%`, `-0.04`) |
| **CBR-MERGE** | Zero-Wave (AST) | FAIL | FAIL | FAIL | **PASS** | **PASS** | `0.175` | `1.027` | `0.142` (`0.390`) | FAIL (`-0.03`, `-0.19→+0.01`) | FAIL (`0.122`, `0.0600`, `2.15×`) | FAIL (`6.11%`, `0.00`) |
| **CBR-MATCH2** | Zero-Wave (borderline) | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | `0.633` | `1.000` | `0.251` (`0.541`) | FAIL (`0.13`, `+0.16→-0.42`) | FAIL (`0.716`, `0.1335`, `6.00×`) | FAIL (`4.69%`, `-0.03`) |
| **CBR-ROTOR** | **Cat. (ii) Wave Ctrl** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **`0.987`** | **`1.000`** | **`0.318`** (`0.565`) | **PASS** (`0.90`, `+0.41→-0.48`) | **PASS** (`0.027`, **`0.0012`**, `8.19×`) | **PASS** (`2.12%`, **`+0.32`**) |

*\*Notes: `2.000×` flux area ratio is imposed by the uniform-beam harness (`n_both = 2 * n_single`). †`TV_L` is the Bohmian fiber-half label value (`_route_from_quotas` pins L fibers to `x < 0`, inflating even `Gaussian-Bell Null` to `0.436`); label-free `TV_min` is `0.3124` asymptotically (`0.3175` at `N = 2,000/slit`) for `CBR-ROTOR` — see [two_branch_duality_and_milestone5_audit.md](two_branch_duality_and_milestone5_audit.md). ‡`AdS/CFT RT` (`λ_MLE = 1.476`) and `'t Hooft 2D XOR` (`λ_MLE = 0.933`) fail `0a` under the repaired `±5%` fringe-period check. §`Polytope Vernier Fold` (`alt_p = 0.012`) is inconclusive on a single seed. `Menger/Sierpiński 3a` has dead two-slit modulo code at Stage-0 (`s_idx ∈ {39, 41}`) and evacuates `x = 0` in `K2`. `Inv-Sq Lattice Funnel` is a sign-free Euler-series rewriting of `|FT|²` limited to equal commensurate slits.*

---

## 4. Killer Diagnostics (`K1–K4`) & 2D Circular-Pinhole Airy Check

![Killer diagnostics K1 through K4 and 2D circular-pinhole Airy comparison](images/holographic_stage0_killer_tournament.png)

- **`K1` — Unequal Slits (`a_L = 2a_R`, fringe sign flip):** Exact scalar optics in this finite-width geometry (`N_F = 0.125`) gives central visibility `0.896` (vs. `0.800` for infinitely narrow `2:1` slits) and a sign flip past `x = ±λL / (2 a_R) = ±40`. `CBR-ROTOR` matches cleanly (`V_ctr = 0.904`, `C_in = +0.41 → C_out = −0.48`).
- **`K2` — Fraunhofer 3-Slit Grating & Sorkin `κ₃`:** Our first run at `L = 200, d = 10` caught a `0.25λ` Fresnel sagitta (`d / (2Δx)`) turning the 3-slit into a near-field pattern; reducing sagitta to `0.025λ` (`λ = 0.05, a = 0.25, d = 1.0, L = 400`, same `Δx = 20`) immediately produced textbook `8.19×` peaks, exact real-allowance `κ₃ = 0.0012` (`0.022` on quantized `N = 2,000/slit` Hamilton quotas — pure rounding floor `0.023`), and `0.027` zeros at `±1/3, ±2/3` in `CBR-ROTOR` — while **`CBR-MATCH2` stayed brightly flat-topped (`0.716` average across the zero windows, exact `κ₃ = 0.1335`)**, confirming the odd-harmonic theorem live.
- **`K3` — Young's Hair & Fresnel U-Waist:** Inside the off-center opaque strip shadow, `CBR-ROTOR` routes `2.12%` of hits into a bright interference line (`C_shadow = +0.32`), while `Menger/Sierpiński 3a` puts `0.00%` and `AdS/CFT RT` / `'t Hooft 2D XOR` dump `18–21%`. In the 1D Fresnel `W50(N_F)` sweep inset, **both** `CBR-ROTOR` and `CBR-MATCH2` recover the U-shaped beam waist minimum near `N_F ≈ 2`, while `CBR-MERGE` stays pinned flat by its `1/N_T` floor.
- **`K4` — 2D Circular Pinhole (Fibonacci Sunflower, `D = 16, L = 1024, λ = 1, 161 × 161` screen, `N_a = 1,200`):**

| 2D Pinhole Model | First Dark Ring `r₁` *(Airy: `1.220`)* | Dark-Ring Min *(Airy: `0.00%`)* | First Bright Ring *(Airy: `1.75%`)* | 8-Sector Azimuthal CV |
| :--- | :---: | :---: | :---: | :---: |
| **CBR-MERGE** | `1.175` | `3.221%` *(floor)* | `3.333%` | `0.03%` |
| **CBR-MATCH2** | `1.225` | **`1.066%`** *(filled in)* | **`3.779%`** *(> 2× tall)* | `0.56%` |
| **CBR-ROTOR (Wave Ctrl)** | **`1.225`** | **`0.053%`** | **`1.764%`** | **`0.29%`** |

---

## 5. Reproducibility & Source Files

- **Modules:** [holographic_stage0.py](../src/helix_percolation/holographic_stage0.py) · [holographic_models.py](../src/helix_percolation/holographic_models.py) · [holographic_stage0_viz.py](../src/helix_percolation/holographic_stage0_viz.py)
- **Script, data & tests:** [run_holographic_stage0.py](../scripts/run_holographic_stage0.py) · [holographic_stage0_results.json](../data/holographic_stage0_results.json) · [test_holographic_stage0.py](../tests/test_holographic_stage0.py)
- **Re-run:** `uv run python scripts/run_holographic_stage0.py` (`~8.3 s` on CPU) · `uv run pytest tests/test_holographic_stage0.py -q` (`9` Stage-0 tests; see [two_branch_duality_and_milestone5_audit.md](two_branch_duality_and_milestone5_audit.md) for the Milestone-5 cyclotomic & audit update).
