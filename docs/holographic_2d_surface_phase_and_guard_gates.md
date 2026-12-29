# Milestone 6: 2D-Surface Holographic Phase & Guard Gates (`0f`, `0g`, `K3b`)

> [!IMPORTANT]
> **Plain-English Bottom Line:**
> - Addressing the core question *"Can photon phase come from the 2D surface of a 3D region using the holographic principle?"*: **The straight-line chord LENGTH can be read off the 2D boundary with zero 3D interior cells; the optical PHASE cannot be born there.**
> - A surface with **tile distances + fold angles (`g_ab, K_ab`)** recovers exact 3D chords via 2D frame rolling (`SDC-DEVELOP`, **bit-identical to `CBR-ROTOR`, `max_diff = 0`**). Intrinsic skin distances alone (`g_ab`) work **only** on a rigid round sphere (`RoundSphereACR`, Archimedes `A_cap = π · chord²` to `8.5e-14 λ`), breaking immediately when dented (`0.0` skin stretch → **`-34.9 λ`** chord, **`4.6 λ`** fringe shift, **`p = 0.005`** rejection at `4,000` photons) or deformed into a rigid spheroid (**`-13.4 λ`** error).
> - Turning boundary distance into interference still requires external **photon wavelength `λ`** and a **2D rotating `SO(2)` clock hand** (Bochner–Stone–Sorkin phase-rigidity theorem).

---

## 1. Visual Summary (Static Explainer + Isometric-Flexing Animation)

![Milestone 6 static explainer: SDC 3-column raw counts, Guard Gates 0f/0g/K3b, Holographic Dividing Line & matrix](images/holographic_m6_surface_phase_rules_and_geometry.png)

*Top: locked raw-count 3-column Rule-#0 layout for `SDC-DEVELOP` (`2,000 | 2,000 | 4,000 = 2.000×`, bit-identical to `CBR-ROTOR`). Middle: Guard Gate `0f` dented-sphere shift & origami box creases (`90°/60°/0°`), plus Guard Gate `K3b` `0° → 72°` wide-angle separation (`SDC-DEVELOP` vs failing Fresnel area tiles). Bottom: Holographic Dividing Line and full Guard-Gate scorecard.*

![Animated isometric flexing test: dented balloon and folding origami box](images/holographic_m6_isometric_flex_anim.gif)

*Paired animation showing zero-stretch skin deformations: denting the south cap of a balloon (`α = 0.00 → 0.60 rad`) leaves every 2D skin distance identical (`0.0`) while shifting true fringes by `4.6 λ` (left); folding the origami box (`0° → 90°`) leaves all tile-to-tile distances fixed while turning flat zero-fringe intensity into Young fringes (right).*

---

## 2. Classification of 2D Surface Data on `∂Ω`

| 2D Surface Data on `∂Ω` | Recovers 3D Chord? | Isometric Dent / Fold Test | Scaling & Optics Verdict | Honest Class |
| :--- | :---: | :---: | :--- | :--- |
| **Topology & Curvature Holonomy** (`∬ K dA`, Chern–Simons) | No | Frozen (`4π`; `0` on flat box) | Fails `2×` scale Gate `0g` (`1.00×` vs required `2.00×`) | Scale-free dead end |
| **Intrinsic 2D Skin Only** (`g_ab`, Archimedes cap area) | Rigid round/convex only (`8.5e-14 λ` on sphere) | **FAIL** (`0.0` skin stretch → `TV = 0.246`, twin-house `TV = 0.443`) | Breaks on any dent, fold, or rigid spheroid (`-13.38 λ`) | Cat. (iii) chord shortcut (sphere-only) |
| **Discrete 2D Tiles** (Fresnel area / `L₁` hops / `L∞` king) | Paraxial or polyhedral | Needs external depth `L` | Area law caps modes (`~π·Area/λ²`); fails `72°` (`0.432`) & Airy (`49.5–52.6%`) | Capacity bound / paraxial approx. |
| **2D Skin + Fold Angles** (`g_ab, K_ab`, `SDC-DEVELOP`) | **Yes, exact (0 bulk cells)** | **PASS** (tracks `0°–90°` & twin houses) | **PASS** `5/5` Stage-0, `K1–K3`, `72°` (`0.0004`), Airy (`1.76%`) | Cat. (ii) boundary duality *(bit-identical to `CBR-ROTOR`)* |
| **Boundary Wave Operators** (Kirchhoff / DtN `Λ_k` / AdS-CFT) | Implicit in kernel | **PASS** (`1.5e-15` interior match) | Exact; AdS/CFT needs Wick rotation `Δ → ik` to oscillate | Cat. (ii) wave PDE moved onto `∂Ω` |

---

## 3. Guard-Gate Suite Results (`0f`, `0g`, `K3b` & Crofton)

- **Bit-identity & Rule #0:** `SDC-DEVELOP` vs `CBR-ROTOR` `max_allowance_diff = 0`; `2,000 / 2,000 / 4,000` detected (`2.000×` area, `0` rejected, `0` stuck). `SDC-INTRINSIC (g only)` collapses to `2/5` Stage-0 gates (`V = 0.012`, `0a` fails).
- **Guard Gate `0f` (Isometric Flex):**
  - **Dented sphere (`α = 0.6 rad`, south cap reflected):** `max |Δg| = 0.00e+00`, arc-length diff `< 1e-6`, Gauss–Bonnet `4π`, chord `199.94 → 165.02` (`-34.92 λ`), `TV = 0.246`, **`~38.7` photons for `5σ`**, `4,000`-photon deviance rejects frozen `ACR` at **`p = 0.0050`**.
  - **Rigid prolate spheroid (`100:100:110`):** Archimedes area law misses pole-to-pole chord by **`-13.38 λ`**; global 3D Weyl re-embedding recovers it to **`2.84e-08 λ`**.
  - **Origami hinge strip (`90°/90°`, `60°/120°`, `45°/45°`, `0°/0°`):** Identical intrinsic distances yield `0` fringes (`max/mean = 1.000`) at `0°/0°` and `TV = 0.874` at `60°/120°`.
  - **Closed 9-vertex Twin Houses (`21` identical edges, `max |Δℓ| = 0.00e+00`):** Convex roof-out vs non-convex roof-in patterns diverge by **`TV = 0.443`**.
- **Guard Gate `0g` (`2×` Homothety at Fixed `λ = 1.0`):** Two-pinhole `k · chord` ratio = **`2.000×`** and angular fringe count rises **`1.857×`**, whereas Gauss–Bonnet local disk holonomy (`1.000×`) and any geometry-locked `λ ∝ R` rule (`1.000×`) fail.
- **Gate `K3b` (Wide Angle `0° → 71.6°`, `RS1` Obliquity, Pinhole Isotropy & Crofton):**
  - `SDC-DEVELOP`: `sin θ` error `0.0020`, `TV = 0.0004` (`40,000 / 40,000` Rule-#0 photons) vs failing `SDC-FRESNEL-TILES` (`TV = 0.4316`, even though Fresnel tiles pass `5/5` paraxial Stage-0!).
  - Exact Rayleigh–Sommerfeld I obliquity at `60°`: `cos³(60°) = 0.125` (2D slit, unweighted `CBR-ROTOR` `8×` high) and `cos⁴(60°) = 0.0625` (3D pinhole, `16×` high).
  - `256 × 256` `1M`-photon sunflower Airy 32-sector anisotropy: `SDC-DEVELOP` **`1.79%`** (`r1 = 1.213`, `ring1 = 1.76%`) vs `SDC-TAXI` **`52.58%`** and `SDC-CHEB` **`49.52%`**.
  - Crofton cut-loop bit-string Hamming check (`4,096` directions, `δ = λ/8`): scaling exponent **`1.0000`**, `rms_Δℓ = 0.0025 λ`, two-slit `TV = 0.0046` (stores extrinsic embedding projections redundantly).

---

## 4. Reproducibility & Files

- **Code:** [holographic_surface_phase_and_guards.py](../src/helix_percolation/holographic_surface_phase_and_guards.py) · [holographic_surface_phase_viz.py](../src/helix_percolation/holographic_surface_phase_viz.py)
- **Runner, data & tests:** [run_holographic_milestone6_surface_phase.py](../scripts/run_holographic_milestone6_surface_phase.py) · [holographic_milestone6_surface_phase.json](../data/holographic_milestone6_surface_phase.json) · [test_holographic_milestone6_surface_phase.py](../tests/test_holographic_milestone6_surface_phase.py)
- **Related reports:** [two_branch_duality_and_milestone5_audit.md](two_branch_duality_and_milestone5_audit.md) · [holographic_optical_scaling_stages_1_to_3.md](holographic_optical_scaling_stages_1_to_3.md)
- **Re-run:** `uv run python scripts/run_holographic_milestone6_surface_phase.py` (`~5 s` on CPU) · `uv run pytest -q`.
