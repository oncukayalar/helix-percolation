# Milestone 5: Calibration Verification, `CBR-CYCLO` (`{2,3,5}`-gon) & Two-Branch Duality

> [!IMPORTANT]
> **Plain-English Bottom Line:** Independent calibration checks verified Milestones 2–4 (`0` critical flaws; all physics headlines hold) and resolved three open questions:
> 1. **Strongest pure-integer counting rule (`CBR-CYCLO`):** An exact, order-free `{2,3,5}`-gon reducer on the `60`-tick clock (`LP = IP` by total unimodularity, `0.60 s` at `512 × 512 × 3,200`) cuts single-slit side lobe 1 nearly in half (**`10.85% → 5.86%`**) and `512²` pinhole ring 1 (**`3.34% → 2.04%`** raw), hitting far-field 3-slit and 5-slit zeros — yet still fails `K1`, `K2`, and Airy because **tick-relabelling (Galois) symmetry** hides the 7 unphysical twin phasors.
> 2. **Sharp Shot-#1 minimal slide (`T_min`):** Exact integer TV-optimal + `W₁`-optimal coupling moves only **`31.24%`** of `CBR-ROTOR` photons (`68.76%` stay put, `0.113 Δx` mean nudge, `≤ 0.35 Δx` in central fringes), proving the earlier `TV_L = 0.565` (`0.436` even on `Gaussian-Bell Null`!) was a Bohmian midline-split labeling artifact.
> 3. **Unified Two-Branch Duality:** The external dense-bulk integer TLM wave PDE reference (`Exp I`, `3 l_P` grid, **currently `CODE-ONLY / NOT YET RUN`**) and this lab's `CBR-ROTOR` (`det(Ψ, JΨ)` 2D boundary clock hand, `4.19 MB` RAM) evaluate the **same Huygens–Kirchhoff sum** — the choice is bulk-local step-by-step vs. boundary-global chords, not waves vs. non-waves.

---

## 1. Visual Summary (Static Explainer + 3-Col Data + Minimal-Slide Animation)

![Two-Branch Bulk-vs-Boundary Duality, Galois Wheel & Shot-#1 Minimal Slide](images/holographic_m5_duality_rules_and_geometry.png)

*Static companion diagram explaining the bulk-vs-boundary duality, the 60-tick character hierarchy (`MATCH2 → CYCLO → ROTOR`), and the exact `31.24%` minimal sub-fringe slide vs. Bohmian midline wall.*

![CBR-CYCLO 3-column layout, far-field 3/5-slit fine notches, Airy/lobe zoom & Two-Branch matrix](images/holographic_m5_cyclo_3col_and_sorkin.png)

*Top left: locked raw-count 3-column layout for `CBR-CYCLO` (`2,000 | 2,000 | 4,000 = 2.000×`). Top right: far-field 3-slit & 5-slit fine-notch scans showing Galois-pinched valleys. Bottom left: single-slit side-lobe & `512²` pinhole ring-1 rescue. Bottom right: Two-Branch master pass/fail & memory matrix.*

![Animated 31.2% minimal sub-fringe slide and 3-slit zero progression](images/holographic_m5_minimal_slide_anim.gif)

*Paired animation: left panel morphs `4,000` conserved photons from `P_L + P_R` to Young fringes under exact `T_min` coupling (`68.2%` stationary green dots, `31.8%` sliding orange dots at `N = 2,000/slit`, `0` deleted); right panel steps through `CBR-MERGE → CBR-MATCH2 → CBR-CYCLO → CBR-ROTOR` on the 3-slit grating.*

---

## 2. Harness & Calibration Fixes Applied in Milestone 5

No `CRITICAL` flaw was found; all 8 `MODERATE` items and key minor items have been fixed directly in code and verified by refreshed JSON runs ([../data/holographic_stage0_results.json](../data/holographic_stage0_results.json), [../data/holographic_optical_scaling_results.json](../data/holographic_optical_scaling_results.json)):

| Audit Finding | Before (`60424ef` / `17c7016`) | Fixed in Milestone 5 |
| :--- | :--- | :--- |
| **Gate `0b` pseudo-replication** *(3/3 flagged)* | Deterministic Hamilton(25) repeated 40× (`Gaussian-Bell Null` got `f25 V = 0.9995, p = 0.005`) | True i.i.d. fresh-chamber draws inside `_route_from_quotas` (`Gaussian-Bell Null` now `V = 0.125, p = 0.0647`; `CBR-ROTOR` passes `ret = 1.012`) |
| **Gate `0a` missing period check & uncovered window** | `AdS/CFT RT` (`λ = 1.476`) & `'t Hooft XOR` (`λ = 0.933`) passed `0a`; empty dark window gave `z = 10⁹` | Added `±5%` period check & `not uncovered_window` (both now cleanly FAIL `0a`) |
| **Gate `0d` missing** *(3/3 flagged)* | Only `0a, 0b, 0c, 0e` returned | Explicit `0d_calibration` added (incoherent single-slit null + analytic `sinc²·cos²` positive control; `PASS` on all 9 runs) |
| **`M1` zoom vs coarse null** | Observed got zoom grid, bootstrap null got coarse only (`9.7–13.7%` FPR at `α = 0.05`) | Significance now compares `dd_coarse` against coarse-grid `D99`; zoom kept for MLE refinement only |
| **`K2` Sorkin `κ₃` rounding floor** | `CBR-ROTOR` reported `0.022` (pure Hamilton rounding floor `0.023`) | Added exact real-allowance `sorkin_k3_exact`: **`ROTOR 0.0012`**, `SIGNED 0.0516`, `MERGE 0.0600`, `MATCH2 0.1335`, `CYCLO 0.1658` |
| **AST hygiene loophole & `int64` wraparound** | Class-body-only AST check (missed `CBRRotorModel`!) + silent wrap past `92,681 λ` | Transitive same-module AST closure (verified to catch `CBRRotorModel`!), pure-int Newton `isqrt`, and `OverflowError` guard at `r² ≥ 2⁶²` |
| **Stage-2B Fresnel wide-angle clamp & `1/D` tautology** | `MATCH2` Sweep-B blew up to `diff = 37.30`; `1/D = -1.0000` used scaled `u`-grid | Consistent dimensionless Fresnel spans (`ROTOR diff = 0.050`, `MATCH2 diff = 0.123`); fixed physical-unit parabolic `1/D = -1.0024` |
| **Stage-3C 8-sector `D₄` symmetry paradox** | 8 sectors masked Cartesian 4-fold staircase (`0.04%` vs `0.52%`) | Switched to **32 sectors**: `MATCH2` sunflower **`1.41%` vs Cartesian `18.14%`** (`ROTOR: 0.71% vs 6.41%`) |

*(Note: `Polytope Vernier Fold`'s single-seed `alt_p = 0.012` remains inconclusive; `Menger/Sierpiński 3a` has dead two-slit modulo code at Stage-0 and now cleanly marks `K2` `uncovered_center = True` instead of `1.86 × 10¹⁰`.)*

---

## 3. `CBR-CYCLO` (`{2,3,5}`-gon) Results & Galois Obstruction

On a `60`-tick clock (`_CYCLO_LFP = 30,720 = 512 × 60`), polygon strides `{30, 20, 12}` have `gcd = 2`, splitting into **two independent `2 × 3 × 5` boxes**. Removing redundant moves reduces each coset to a 3-variable `L`-natural-convex problem over pentagon offsets `(z₀, z₁, z₂)` with closed-form clamped-median triangles (`eta[c]`). In the unconstrained lattice quotient, the incidence matrix is bipartite `K_{5,3}` (**totally unimodular**, so `LP = IP`!). **Greedy orders fail dramatically** (suboptimal on `84–97%` of real screen points by `8–25%`, collapsing back to `MATCH2` physics!).

Exact counterexamples verified in [../tests/test_holographic_milestone5_audit.py](../tests/test_holographic_milestone5_audit.py): `{0, 20, 30, 40} → 1`, anti-greedy 9-chord `{0, 8, 10, 18, 28, 30, 48, 50, 58} → 2`, and Lam–Leung weight-6 vanishing sum `{10, 12, 24, 36, 48, 50} → 6` (cone packing) vs. **`0`** (signed `ℤ[ζ₆₀]`).

| Model | `0a–0e` | Stage-0 `V_MLE` | `K1` | `K2` (`z13`, `κ₃_ex`) | `K3` | `a=6` Lobe 1 / `u=0.5` | `512²` Raw Ring 1 / Min | Kernel Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CBR-MERGE`** | `2/5` | `0.175` | FAIL | FAIL (`0.122`, `0.0600`) | FAIL | — | `1.98%` / `1.90%` *(floor)* | — |
| **`CBR-MATCH2`** | **`5/5`** | `0.633` | FAIL | FAIL (`0.716`, `0.1335`) | FAIL | `10.85%` / `91.5%` | `3.34%` / `0.364%` | `1.88 s`* |
| **`CBR-CYCLO{2,3}`** | **`5/5`** | `0.650` | FAIL | FAIL (`0.302`, `0.1665`) | FAIL | — | — | — |
| **`CBR-CYCLO`** (`{2,3,5}`) | **`5/5`** | **`0.650`** | FAIL | FAIL (`0.302`, `0.1658`) | FAIL | **`5.86%`** / `92.9%` | **`2.04%`** / **`0.050%`** | **`0.60 s`*** |
| **`CYCLO-SIGNED`** (`ℤ[ζ₆₀]`) | **`5/5`** | `0.791` | FAIL | FAIL (`0.112`, `0.0516`) | FAIL | `5.70%` / **`45.7%`** | — | — |
| **`CBR-ROTOR`** (`SO(2)`) | **`5/5`** | **`0.987`** | **PASS** | **PASS (`0.027`, `0.0012`)** | **PASS** | **`4.65%`** / **`42.5%`** | **`1.75%`** / **`0.017%`** | `1.99 s`* |

*\*`CBR-CYCLO` ran faster (`0.60 s`) because `_cyclo_isqrt` seeds Newton's step from the neighboring pixel chord (`~1` division), whereas `_isqrt_int64` in `CBR-MATCH2`/`CBR-ROTOR` starts cold from bit-shift scaling.*

**Far-field grating fine-notch scans (`0.05` step, `x ∈ [0, 30]`):**
- **3-slit (`x = 6.67, 13.33`):** `CBR-CYCLO` hits **`0.0012 / 0.0001`** (`at_target: 0.0020 / 0.0009`, width `< 6%`: `0.40 / 1.80` vs. `ROTOR` `3.00 / 3.15` — **`7.5×` pinched**), while `CBR-MATCH2` stays brightly peaked at **`1.0000 / 0.9280`** (`min: 1.0000 / 0.5929` inside the `±10%` core window).
- **5-slit (`x = 4, 8, 12, 16`):** `CBR-CYCLO` hits **`0.0306 / 0.0117`** (width `< 6%`: `0.20 / 0.60` vs. `ROTOR` `2.35 / 3.60`), decisively beating both `CBR-MATCH2` (`1.0000 / 1.0000`) and `CBR-CYCLO{2,3}` (`1.0000 / 1.0000` at exact target points; `0.8342 / 0.4715` core min).

**Why `CBR-CYCLO` still fails real optics (Galois Obstruction):** `MERGE`, `MATCH2`, and `CYCLO` are invariant under relabelling clock ticks `c ↦ j·c` (`gcd(j, 60) = 1`), so `U_cyclo(z) ≥ max_j |σ_j(z)|` sees all 7 unphysical Galois twin phasors, violating the parallelogram law (`1² + 2² = 5 ≠ 4`) and pinching valleys whenever `σ_j ≠ 0`.

---

## 4. Exact Integer Minimal-Rerouting Coupling (`T_min` vs. Bohmian Split)

`min_reroute_coupling` keeps `keep[i] = min(q_L[i] + q_R[i], q_B[i])` photons stationary (mirror-equivariant L/R split) and transports only the surplus to deficits via monotone 1D `W₁` matching (`O(n_bins)`, exact integer, `0` deleted, exact mirror symmetry). At `N_single = 1,000,000`:

| Stage-0 Model | Stationary | Rerouted (`= TV_min`) | `TV_L` (`T_min`) | `TV_L` (Bohmian) | Mean Shift (`T_min`) | Mean Shift (Bohmian) | Max Shift `|x| ≤ Δx` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CBR-ROTOR`** | **`68.76%`** | **`31.24%`** | **`0.3124`** | `0.5644` | **`0.1133 Δx`** | `1.47 Δx` | **`0.35 Δx`** |
| **`CBR-CYCLO`** | `73.57%` | `26.43%` | `0.2643` | `0.5550` | `0.2987 Δx` | `1.28 Δx` | `0.50 Δx` |
| **`CBR-MATCH2`** | `74.83%` | `25.17%` | `0.2517` | `0.5415` | `0.2831 Δx` | `1.52 Δx` | `0.50 Δx` |
| **`Gaussian-Bell (Null)`** | **`99.98%`** | **`0.02%`** | **`0.0002`** | **`0.4360`** | **`0.0002 Δx`** | `1.11 Δx` | `0.25 Δx` |

---

## 5. Verified Two-Branch Comparison (Dense Bulk vs. 2D Holographic Boundary)

| Track | Spatial Domain & RAM | `0a` Alt-Slit | `0b` First-25 | `0c` Low-Flux | `0e` Rule #0 | Real Optics (`K1–K3`, `sinc²`, Airy) | Mechanism Class |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Exp G / H`** *(external dense-bulk ref.)* | 3D Bulk `102–328 MB` (`50M` 2D: `1.86 GB`) | **FAIL** (`4,000/4,000` match) | **FAIL** (`p = 0.725`) | **FAIL** (`-0.172/dec`) | **PASS** | None (`1/a`, `sinc²`, Airy absent) | Passive cross-shot memory CA |
| **`Exp I`** *(external dense-bulk ref., `CODE-ONLY`)* | 3D Bulk `3 l_P` subgrid (`~1.07 GB` peak est.) | **`NOT YET RUN`** | **`NOT YET RUN`** | **`NOT YET RUN`** | **`CODE-ONLY`** | Stage-0 code only (no `K1–K3`/Airy) | Discrete integer TLM wave PDE + token *(odd-sum `∑p²` loss noted)* |
| **`CBR-MERGE`** *(this lab)* | 2D chords, `4.19 MB` (`512²`) | FAIL | FAIL | FAIL | **PASS** | FAIL (floor `1/N_T`) | Strict zero-wave (trivial char.) |
| **`CBR-MATCH2`** *(this lab)* | 2D chords, `4.19 MB` (`512²`) | **PASS** | **PASS** | **PASS** | **PASS** | FAIL (`K2 = 0.716`, `ring1 = 3.34%`) | Zero-wave borderline (`ℤ₂` sign) |
| **`CBR-CYCLO`** *(this lab)* | 2D chords, `4.19 MB` (`512²`) | **PASS** | **PASS** | **PASS** | **PASS** | PARTIAL (`lobe1 = 5.86%`, `ring1 = 2.04%`, fails `K1/K2`) | Pure-int `{2,3,5}` cone, Galois-inv. |
| **`CBR-ROTOR`** *(this lab)* | 2D chords, `4.19 MB` (`512²`) | **PASS** | **PASS** | **PASS** | **PASS** | **PASS (`K1–K3`, `sinc²`, `512²` Airy)** | **Cat. (ii) 2D clock hand (zero PDE)** |

> **Artifact Note on External Reference `Exp I`:** `photon_integer_link_pulse_ca.py`, its runner script, and pytest are not bundled in this repository, and `data/photon_exp_i_integer_link_pulse_stage0.json` has **not yet been generated** — no `Exp I` metrics are estimated here.

---

## 6. Reproducibility & Source Files

- **Modules:** [holographic_cyclotomic_and_duality.py](../src/helix_percolation/holographic_cyclotomic_and_duality.py) · [holographic_duality_viz.py](../src/helix_percolation/holographic_duality_viz.py)
- **Script, data & tests:** [run_holographic_milestone5_audit.py](../scripts/run_holographic_milestone5_audit.py) · [holographic_milestone5_audit_and_duality.json](../data/holographic_milestone5_audit_and_duality.json) · [test_holographic_milestone5_audit.py](../tests/test_holographic_milestone5_audit.py)
- **Related docs:** [holographic_stage0_trilemma_and_tournament.md](holographic_stage0_trilemma_and_tournament.md) · [holographic_optical_scaling_stages_1_to_3.md](holographic_optical_scaling_stages_1_to_3.md)
- **Re-run:** `uv run python scripts/run_holographic_milestone5_audit.py` (`~15.3 s` on CPU) · `uv run pytest -q`.
