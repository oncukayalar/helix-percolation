# Discrete Integer Optics and Sparse-Graph 1/r Gravity

### Holographic Boundary Shells, Phase Rigidity, and Emergent Transport — A Visual Plain-Language Guide

> [!TIP]
> **How to read this guide:** Every section below mirrors the exact title and headline of the research paper, rewritten in plain, everyday language with pictures, diagrams, and moving animations doing the heavy lifting.

---

## Abstract & Big Picture

Textbooks usually paint light as smooth waves made of infinite decimal numbers filling every inch of empty 3D space. Yet light only ever arrives as whole, indivisible particles (**photons**), and the **holographic principle** hints that the information inside a room really lives on its 2D walls rather than its empty volume. This paper builds an entire working world of light — and even weak **1/r gravity** — using only **whole numbers** (no decimals, no sines or cosines, no Fourier transforms, and **zero deleted photons**), on hollow 2D shells enclosing empty space.

| What Textbooks Assume | What This Paper Uses Instead | What Emerges Without Cheating |
| :--- | :--- | :--- |
| Smooth real numbers filling 3D space | Whole numbers only (integers) | Double-slit, 3-slit, and circular Airy diffraction rings |
| Dense 3D grids full of empty-space voxels | Hollow 3×3×3 bricks + empty-void straight lines | Area-law memory scaling (1,024³ → 6 MB instead of billions of cells) |
| Floating-point sine & cosine waves | A 64-tick whole-number clock hand | Two-photon bunching, Bell entanglement (S = 478/169), wire-grid polarizers |
| Newton's 1/r formula typed into space | One hollow 26-node brick + neighbor averaging | Steady 1/r gravity (survives 20%–30% deleted nodes) & Einstein 2× bending |
| Dropping particles to make dark bands | Rule #0: 1 photon in = 1 photon out | Dark zeros empty cleanly by sliding 31.24% of photons to bright peaks |

---

## 1. Introduction

We want to know how little machinery nature actually needs to behave like light and weak gravity. Two big clues point in the same direction: light is detected one whole click at a time, and the **holographic principle** tells us that a 3D region's degrees of freedom scale with its surface area, not its inner volume.

To keep ourselves honest, we lock down **Rule #0 (strict 1-in = 1-out photon conservation)**. When you open a second identical slit, **twice as many photons** must hit the screen (2.000× total area). Many particle simulations fake dark interference bands by throwing away unlucky photons or rescaling peaks to 1.0 — here, **not a single photon may vanish or get stuck**. Every dark valley (0×) must empty purely by shifting photons into bright constructive peaks (4×).

```mermaid
flowchart LR
    Beam["Incoming Beam (N_beam)"] --> Refl["Reflected Back (N_refl)"]
    Beam --> Block["Blocked by Mask (N_blocked)"]
    Beam --> Tx["Passed Through Slits (N_tx)"]
    Tx --> Det["Hit Detector Screen (N_detected)"]
    Tx --> Out["Missed Wide Window (N_outside = 0 on closed screen)"]
    Zero["Deleted = 0  |  Stuck = 0"] -. "Enforced at every plane" .-> Det
```

### The Three Core Questions of the Paper

- **Minimal structure of wave phase:** Why do simple path counts — and even clever triangle/pentagon cancellations — break on multi-slit experiments, and what is the simplest whole-number clock hand that fixes them?

- **Minimal microscopic rearrangement:** When a second slit opens, what is the smallest fraction of individual photons that must change landing spots?

- **Unified integer optics and emergent 1/r gravity:** Can one whole-number, boundary-sparse engine run spin-1 polarization, entangled photon pairs, broken-bond disorder, thick metal slits, and emergent 1/r gravitational lensing together?

![Three-column photon paths from source through slits A and B to the detector screen](images/anim_3col_slit_paths.gif)

---

## 2. Methodology: Falsification, Shells, and Integer Clocks

The biggest trap in discrete physics is accidentally sneaking continuous wave formulas in through the back door. Every piece of this engine is built from simple, transparent whole-number blocks arranged in a single pipeline:

```mermaid
flowchart LR
    Bricks["Hollow 3×3×3 Bricks (empty void = 0 cells)"] --> Chord["Straight-Line Chord (integer sqrt)"]
    Chord --> Clock["64-Tick Whole-Number Clock Hand"]
    Clock --> Hamilton["Exact Hamilton Quota Rounding"]
    Hamilton --> Router["Keep-and-Slide Ticket Router (0 deleted)"]
```

![Unified architecture board showing hollow 3x3x3 bricks, 64-tick circle, Keep-and-Slide routing, and multi-hop pipeline](images/unified_holographic_rules_and_geometry.png)

### 2.1 Falsification Protocol and Exact Integer Apportionment

Before trusting any rule, it has to pass **six "no-cheating" optical smell tests** on the same double-slit benchmark:

| Test | Plain-English Check | Why It Catches Fake Models |
| :--- | :--- | :--- |
| 1. Simultaneous vs. alternating | Both slits open makes fringes; one slit at a time adds smoothly | Catches rules that ignore timing of shutters |
| 2. No cross-shot memory | Fringes already show up inside the first 25 photons in fresh chambers | Rules out hidden trails left behind by earlier shots |
| 3. Arrival-interval invariance | Waiting a year between photons changes nothing | Rules out time-dependent buildup tricks |
| 4. Unequal-slit asymmetry | Making one slit 2× wider matches finite-width contrast (0.896) and flips sign | Catches simple point-slit approximations |
| 5. Three-slit additivity | Peaks near 9× (8.19× finite), dark valleys at 1/3 and 2/3, Sorkin κ₃ ≈ 0 | Catches broken three-way interference rules |
| 6. Opaque-strip diffraction | A thin hair in the beam creates a bright line right inside its shadow | Confirms real wave bending around edges |

To turn whole-number brightness scores into exact photon counts with **zero rounding loss**, we use **Hamilton largest-remainder apportionment**: give every detector bin its whole-number floor share, then hand out leftover single photons to the bins with the biggest remainders (breaking ties symmetrically). Three stateless tricks pick which shot goes next: a **golden-ratio coprime stride** for exact finite-batch totals, **independent coin-flip draws** for the first-25 fresh-chamber check, and a **60-bit Feistel counter** for live random broken bonds.

![Shot-by-shot photon build-up from shot 1 to 25 to 4,000](images/holographic_stage0_buildup_anim.gif)

### 2.2 Holographic Boundary Geometry and Area-Law Sparsity

Imagine comparing a solid cube of side L against its outer skin (6 faces of area L²). At **L = 6**, the skin tile count (6 × 6² = 216) equals the cube's entire cell count (6³ = 216). Beyond L = 6, empty interior volume grows faster than the surface — so we stop filling the middle! Every wall and obstacle is built from **hollow 3×3×3 bricks** (26 outer shell cells sealing 1 unallocated center cell). Photons leap directly across empty space along straight-line chords, costing **zero memory and zero runtime** for the void.

### 2.3 The 64-Tick Gaussian-Integer Clock and Discrete Chord Propagator

Instead of calling floating-point sine or cosine, we spin a clock hand made of two whole numbers **(P, Q)** using four tiny integer starter steps: (29, 12), (5, 1), (61, 6), and (61, 3). Every single one of its 64 ticks lands on the **exact same circle**: **P² + Q² = 717,777,104,200**, within **0.09° (1.59 mrad)** of perfectly even spacing. Quarter-turns are exact coordinate swaps with a sign flip. Distance along each chord comes from integer square root, scaled directly to a tick count and whole-number brightness weight (using 120-bit two-limb integers whenever sums grow huge, so nothing ever overflows).

![Animated 64-tick whole-number phase clock showing two slit hands adding head-to-tail from 0x dark valley to 4x bright peak](images/anim_64tick_clock.gif)

### 2.4 Offline Verification and Independent Continuum Referees

Nothing is taken on faith. Four separate, 100% offline audit layers check the entire paper with zero cloud calls:

- **Zero-float code & machine-code scans:** All 5 core integer modules pass strict syntax allowlists, and all 33 public compiled kernels (56 total compiled functions) in the two newest cores are verified free of floating-point CPU instructions.

- **90 machine-checked Lean 4.35.0 proofs:** Formal computer proofs covering conservation, clock symmetries, Galois-breaking, optimal routing, Sorkin additivity, and circular pores.

- **Z3 overflow proofs & fuzzing:** Automated checks prove 64-bit integers never silently wrap around, plus 200 randomized property tests.

- **Independent physics referees:** 80-digit high-precision calculus integrals and standalone C99 Maxwell wave (Yee FDTD) simulations sharing zero code with the integer engine.

![Four-pillar 100% offline verification dashboard covering Lean 4, Z3 SMT, Hypothesis fuzzing, 80-digit mpmath, and C99 Yee FDTD](images/unified_offline_validation_suite.png)

---

## 3. Phase Rigidity, Cyclotomic Bounds, and Boundary Geometry

**Theorem 1 — Positivity Exclusion:** If opening a second slit can only *add* positive path counts, the brightness at any spot can never drop below the single-slit brightness. That instantly rules out naive path counting, geometric line counts, and standard percolation sponges. To make dark zeros (0×) while doubling total area (2.000×), the cross term between slits *must* go negative in dark bands and positive in bright peaks so it averages to zero overall.

Adding a third slit tests **Sorkin's parameter κ₃** — a clever combination that subtracts all single- and two-slit totals from the three-slit pattern to catch any forbidden three-way interference. In real quantum optics, **κ₃ = 0**.

### 3.1 Cyclotomic {2,3,5} Reduction and the Galois Obstruction

Could we skip the 2D clock hand and just cancel paths in **opposite pairs (2s), triangles (3s), and pentagons (5s)** like clock hands pointing to 12, 4, and 8 o'clock? Using an exact 60-tick solver gets surprisingly close on single slits (dropping side-lobe error from 10.85% down to 5.86%), yet it still crashes on unequal slits and explodes Sorkin's 3-slit test (**0.3315** vs **0.0023**).

**Proposition 2 — Galois Twin-Phasor Obstruction:** Algebraic symmetry forces any order-free root-of-unity cancellation rule to drag along **7 unwanted "ghost twin" frequencies** at the same time. Those ghost twins violate the parallelogram law (giving 8 ≠ 4 on two perpendicular hands), pinch three-slit dark valleys **7.5× too narrow**, and forbid κ₃ = 0. Our 64-tick whole-number clock hand **breaks that twin symmetry** and clears every single test at once.

```mermaid
flowchart TD
    Pos["Positive Path Counts (Theorem 1: cannot form dark zeros)"] --> Pair["Opposite-Pair Cancellation (fails 3-slit dark orders)"]
    Pair --> Cyclo["{2,3,5} Polygon Cancellation (blocked by 7 Galois ghost twins, κ₃ = 0.3315)"]
    Cyclo --> Rotor["64-Tick Whole-Number Clock Hand (breaks twin symmetry, passes all tests, κ₃ = 0.0023)"]
```

| Transport Rule | Alt. Shutter | Visibility | Unequal Slits | 3-Slit Sorkin κ₃ | 1st Airy Ring |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Positive path-merge count | Fail | 0.175 | Fail | 0.1200 | 1.98% (haze floor) |
| Opposite-pair (Z₂) matching | Pass | 0.633 | Fail | 0.2669 | 3.34% |
| {2,3,5} polygon reducer | Pass | 0.650 | Fail | 0.3315 | 2.04% |
| Signed 60-tick ring sum | Pass | 0.791 | Fail | 0.1032 | 1D only |
| **64-tick SO(2) clock hand** | **Pass** | **0.987** | **Pass** | **0.0023** | **1.75%** |
| Exact textbook wave optics | Pass | 1.000 | Pass | 0.0000 | 1.75% |

![Paper Figure 1 showing locked double-slit conservation, single-slit side lobes, and three-slit grating zeros](../paper/figures/fig1_interference_and_conservation.png)

### 3.2 Holographic 2D Boundary-Chord Duality

Can an ant crawling strictly along the 2D skin of a shape figure out the true straight-line 3D chord through empty space? Three stress tests pinpoint exactly what information must live on the boundary:

- **Role of extrinsic curvature:** Measuring 2D skin distances *alone* fails as soon as you dent a balloon or fold an origami hinge — skin distances stay unchanged while the straight 3D chord shrinks by **−34.92 λ**! Adding the **fold angles between adjacent surface tiles** lets the boundary reconstruct every 3D chord bit-identically with zero interior cells.

- **Fixed-wavelength scale sensitivity:** Doubling the entire room size at fixed light color doubles the fringe phase (2.000×), which purely topological rules miss.

- **Wide-angle obliquity and isotropy:** Exact whole-number tilt weights match textbook wide-angle diffraction out to 71.6° (error 0.0028), and arranging pinhole dots on a golden-angle sunflower spiral slashes directional bias from **52%–60%** (square grids) down to **0.78%**.

![Animated isometric flexing test showing a dented sphere and folding origami hinge changing true 3D chords while 2D skin distances stay fixed](images/holographic_m6_isometric_flex_anim.gif)

---

## 4. Minimal Optimal-Transport Rerouting

Once we conserve every photon, a natural question pops up: **when the second slit opens, how many individual photons actually have to move?**

**Theorem 3 — Minimal Rerouting and Midline Wall Bounds:** Think of every detector bin as holding a pile of single-slit photons. **Keep-and-Slide** leaves every photon that already fits in place (**keep = min(L + R, Both)**) and slides *only* the leftover excess from dark valleys into nearby bright peaks. Theorem 3 proves nobody can beat this fraction (**V/π ≈ 31.4%**, matching our **31.24%** benchmark at visibility 0.9873 — leaving **68.76% of photons untouched**, with movers shifting just **0.36 fringe spacing** on average). By contrast, forcing 1D **non-crossing Bohmian streamlines** traps left-slit photons on the left half of the screen, creating an invisible **"midline wall"** that needlessly shoves **43.60%** of photons even when there is zero interference — and **56.44%** with fringes!

```mermaid
flowchart LR
    Slits["Single-Slit Counts L + R  →  Double-Slit Count B"] --> KS["Keep-and-Slide (Optimal Transport)"]
    Slits --> Bohm["Static Non-Crossing Streamlines (Bohmian 1D)"]
    KS --> KSOut["31.24% move (~V/π)  |  68.76% stay put  |  0% move with no fringes"]
    Bohm --> BohmOut["56.44% move  |  43.60% midline-wall shift even with no fringes"]
```

| Coherence / Routing Comparison | Stay Put | Must Move | Mean Shift (all photons) | Non-Crossing Wall |
| :--- | :---: | :---: | :---: | :---: |
| **Keep-and-Slide (full coherence, 1M/slit)** | **68.76%** | **31.24%** | **0.113 fringe** | 56.44% |
| {2,3,5} polygon reducer | 73.57% | 26.43% | 0.299 fringe | 55.50% |
| Opposite-pair (Z₂) matching | 74.83% | 25.17% | 0.283 fringe | 54.15% |
| Exact additive (no interference) | 100.00% | 0.00% | 0.000 fringe | 43.60% (Gaussian null) |
| Coherence fade (ξ = ∞ → 50 → 15 → 5 → 1.25 λ) | 68.3% → 99.1% | 31.65% → 0.90% | Visibility 0.979 → 0.000 | Area locked 2.000× |

![Animated 31.24% minimal sub-fringe slide and 3-slit dark-zero progression](images/holographic_m5_minimal_slide_anim.gif)

---

## 5. Discrete 3D Wave Optics on Sparse Holographic Shells

Putting the hollow 3×3×3 bricks, 64-tick clock, and Keep-and-Slide router together scales straight up to full 3D optics — with zero decimals and zero filled empty space:

- **Huge memory savings:** At box size **1,024**, a dense 3D grid needs **1.07 billion voxels**; our hollow-shell stage uses **3.03 million cells (6.01 MB static)**. Making the empty gap **8× wider** barely touches runtime (**99.9 vs. 101.9 µs**).

- **Multi-hop waves & classic surprises:** Chaining two planes in 3D lets middle-wall interference open and close total flux like a faucet (**F = 1 + cos γ**), keeps solid shields completely leak-proof (**0 core leak** vs 33.5 million unshielded), and produces the famous **Arago–Poisson bright spot** right behind a solid disc (**0.832** vs **0.841** exact).

- **Textbook 3D Airy rings:** Firing **10,000,000 photons** through a circular hole builds a **512 × 512** Airy bullseye in **0.54 seconds** — first ring **1.747%** (exact 1.750%), second ring **0.413%** (exact 0.416%), circular symmetry within **0.70%**.

![Progressive 512x512 circular pinhole photon build-up from 100 to 10,000,000 photons](images/holographic_stage3_airy_buildup.gif)

![Animated Keep-and-Slide morph paired with 2-hop mid-wall interior flux sweep](images/unified_holographic_slide_and_multihop_anim.gif)

![Paper Figure 2 showing the holographic 6/L_box occupancy ceiling and 512x512 Airy rings](../paper/figures/fig2_sparsity_and_airy.png)

---

## 6. Spin-1 Polarization, Coalescence, and Entanglement

Real light vibrates in two sideways directions (horizontal **H** and vertical **V**). Giving each photon **two** whole-number clock hands unlocks three iconic quantum optics phenomena — still using zero floating-point math.

```mermaid
flowchart LR
    Pair["Two-Component Photon (H, V)"] --> Eraser["Polarizers & Quantum Eraser (H/V hides fringes; ±45° restores)"]
    Pair --> HOM["50:50 Beam Splitter HOM (2 identical photons exit together: 0.000)"]
    Pair --> Bell["Two-Arm Entangled Bell-CHSH (S = 478/169 = 2.8284 at 100% detection)"]
```

- **Polarization optics and 3D quantum erasure:** Rotating analyzer angles hits Malus's cos²θ law to **R² = 1.000000**. Tagging the left slit **H** and right slit **V** reveals which slit each photon took, wiping out fringes (visibility drops from 0.942 to 0.027). Placing **+45°** or **−45°** filters downstream erases that tag, bringing back complementary fringes and anti-fringes that lock together like puzzle pieces and add right back to the flat H/V sum.

- **Two-photon Hong–Ou–Mandel coalescence:** Send two identical photons into opposite sides of a rational 50:50 splitter at the exact same instant and they **always leave together** out the same exit (**0.000** separate clicks across 16 wavelengths). Antisymmetric singlet pairs do the exact opposite (**1.000** separate clicks), while mismatched photons stay flat at **0.500**.

- **Entanglement and exclusion of efficiency loopholes:** Sending entangled pairs to Alice and Bob shrinks state memory **27.4×** using small per-arm 2×2 tables. Whole-number Pythagorean analyzer angles (1,0), (1,1) and (12, ±5) score **S = 478/169 ≈ 2.82840** — hugging quantum mechanics' **2√2 ≈ 2.82843** ceiling with **100% of pairs detected** and zero faster-than-light signaling drift. A Pearle-type hidden-variable cheater reaches 3.267 only by throwing away **38.8%** of its pairs — instantly caught and banned by Rule #0!

![Animated two-photon Hong-Ou-Mandel bunching and 3-phase quantum eraser complementarity](images/anim_spin1_hom_eraser.gif)

![Paper Figure 3 showing broadband HOM dip, polarization mismatch, and Bell-CHSH S comparison bars](../paper/figures/fig3_hom_and_bell.png)

---

## 7. Emergent 1/r Gravity on Sparse Lattice Graphs

Now we remove the last flat-space crutch. We **never type Newton's 1/r formula, 1/b bending, or ln b delay into empty space**. Instead, we drop one hollow 26-node **3×3×3 source brick** into a sparse ball of 6-neighbor lattice nodes (radius 34 steps), let each node repeatedly trade activity with its neighbors, and add a gentle drain at the outer rim so energy settles instead of piling up forever.

```mermaid
flowchart LR
    Shell["Hollow 26-Node Brick (center = empty, 0 leak)"] --> Relax["Local Neighbor Averaging (survives 20%–30% deleted nodes)"]
    Relax --> Field["Emergent Steady 1/r Potential (slope −0.985 full, −1.082 diluted)"]
    Field --> Space["1× Space-Ruler Stretch"]
    Field --> Time["1× Clock-Tick Slowdown"]
    Space --> GR["Combined Einstein 2× Bend & Shapiro Delay (1.997×)"]
    Time --> GR
```

A steady **1/r field emerges naturally** (slope **−0.985** full, R² = 0.99984) — and keeps working even when **20% or 30% of the vacuum nodes are randomly deleted** (slopes **−1.082** and **−1.095**, slightly steeper because the outer rim drains slightly faster than the porous middle conducts). Because keeping 70%–80% of nodes sits well above the **31.16%** 3D simple-cubic site-percolation threshold, causal integer neighbor waves propagate hop-by-hop strictly along surviving 6-neighbor bonds — detouring around the missing-site holes with zero leakage into the absent brick core — before relaxing into the steady 1/r potential. Feeding that emergent field into light with equal space-and-time weight produces four classic gravity signatures:

- **Dual-channel light deflection:** Space stretching alone bends light by **1×** (Newton's prediction); clock slowing alone bends by **1×**; together they give **1.9971×** — Einstein's famous factor-of-2 General Relativity deflection across impact parameters b = 6 to 20.

- **Polychromatic Shapiro group delay:** Two-photon broadband pulses grazing the shell arrive late by **1.9975×** either single channel alone, hugging the exact analytic delay curve (R² = 0.999991 full; 0.98992 on the 20%-deleted graph).

- **Gravitational quantum phase and 3D caustics:** Double slits sitting inside the emergent gradient pick up a clean linear quantum phase shift (R² = 1.00000, span 2.438 rad) while keeping raw κ₃ = 0, and a curved axisymmetric shell focuses light into a **12.65× to 15.03×** bright ring caustic with **0 core leak**.

![Animated percolation wave stepping along surviving lattice bonds around 25% missing sites to form a 1/r field and bend light by 2x](images/anim_emergent_gravity_relaxation.gif)

![Paper Figure 4 showing emergent 1/r shell potential, 2x deflection, and HOM Shapiro delay](../paper/figures/fig4_emergent_gravity.png)

---

## 8. Disorder, Sub-Wavelength Waveguides, and Curved Vector Optics

A real theory has to survive when **every single piece runs at the same time**: random broken phase bonds, emergent 1/r gravity, thick metal slits and circular holes, and two-handed spin-1 polarization.

### 8.1 Percolation Decoherence on Flat and Curved Holographic Shells

Connect neighboring slit ports and intermediate brick-wall sites along the aperture boundary shell using phase bonds that carry deterministic 24-bit Feistel resistance thresholds and open whenever the threshold falls below **p** (random-threshold percolation). On each photon shot, a connected cluster [u_L, u_R] grows bond-by-bond outward from the entry port **along the 2D boundary shell** until it hits a snapped bond — while the empty 3D void beyond the wall stays free of bulk grids and carries straight integer chords. Ports inside the same surviving cluster add like waves; separate clusters add like plain light particles. Lowering p from 1.0 down to 0.0 smoothly melts gravitationally shifted interference fringes into a calm classical lump (visibility 0.957 → 0.005, rerouting 29.26% → 0.00%) while locking total flux at **2.0000×** and keeping curved 3-slit Sorkin **|κ₃| ≤ 0.00471 < 0.005** (a deliberately rigged control blows up to **0.3203**). When every bond breaks (**p = 0**), coherence shrinks down to single sub-wavelength ports (λ/4), erasing the wavefront bend too — unlike starlight, whose coherence patches are far wider than a wavelength.

![Animated aperture-shell bond percolation growing coherent clusters along the slit wall and launching straight void chords onto the curved 1/r screen](images/anim_aperture_bond_percolation.gif)

### 8.2 Sub-Wavelength Waveguides, Circular Pores, and Curved Vector Erasure

- **Cutoff suppression and wire-grid polarization:** When a slit is cut through a thick wall (0.75 λ thick) narrower than **half a wavelength (0.50 λ)**, electric fields parallel to the wall bounce back (**99.998% reflected into N_refl**, never deleted!), while perpendicular fields glide right through. One narrow slit becomes a **43,691× wire-grid polarizer** matching standalone C99 Maxwell wave simulations (Malus R² = 1.000000).

- **Trigonometric-free 3D circular pores:** A tiny round hole (diameter 2.6 lattice units) lets the symmetric **TE₁₁** beam pass at **58.82%** while blocking **TM₀₁** (0.91%), preserving **99.86%** circular polarization purity using whole-number angle doubling with zero trig calls.

- **Curved-space spin-1 lensing and 3D quantum erasure:** Polarized light bends across the 1/r shell (**12.59×** focus) with zero fake birefringence, and putting **±45°** erasers behind a curved 3D double-pinhole restores gravitationally shifted fringes (V = 0.998 / 0.999, shift −2.388 rad) that add identically back to the marked envelope.

![Animated curved-space phase-bond decoherence paired with thick-slit sub-wavelength waveguide cutoff](images/anim_percolation_and_waveguide.gif)

![Paper Figure 5 showing curved-space live percolation, 2x deflection, and log-scale 3-slit Sorkin test](../paper/figures/fig5_curved_percolation_and_sorkin.png)

![Paper Figure 6 showing thick-slit cutoff vs dual-pol Maxwell FDTD, wire-grid Malus law, circular TE11 pore, and curved 3D quantum eraser](../paper/figures/fig6_waveguides_and_quantum_eraser.png)

![Capstone X1-X6 unification scorecard showing all six gates passing offline](images/unified_u8_rules_and_geometry.png)

---

## 9. Discussion and Scope Limitations

Three big lessons stand out: **whole numbers on hollow 2D shells** go astonishingly far for massless light; the **places where simpler ideas break** (Galois ghost twins, the 43.6% Bohmian midline wall, Pearle's dropped photons) reveal what physics truly needs; and **emergent 1/r gravity survives serious disorder** (20%–30% missing space).

To stay completely transparent, the paper draws a crisp map between what is mathematically **proved**, what is **checked numerically**, what is **encoded as integer formulas**, and what still belongs to **future work**:

```mermaid
flowchart TD
    Core["Exact-Integer Holographic Photon Framework"] --> Proved["Formally Proved (90 Lean 4 Proofs): Conservation, 64-Tick Clock, Galois Break, Keep-and-Slide TV, Sorkin = 0"]
    Core --> Refereed["Checked vs Independent Referees: RS1 Integrals, Arago-Poisson, HOM, Bell, C99 Maxwell FDTD"]
    Core --> Encoded["Fixed-Point Formulas Put In: Thick-Wall Cutoff Polynomials, Circular TE11 Bessel Series, 1:1 GR Coupling"]
    Core --> Future["Not Yet Included (Future Work): Massive Matter, Spin-1/2 Fermions, Pauli Exclusion, Gravity Waves"]
```

| Scope Boundary | Plain-English Meaning |
| :--- | :--- |
| 1. Proofs vs. simulations | Lean 4 proves the discrete algebra and TV bound; diffraction, gravity, and waveguides are tested numerically against calculus and Maxwell FDTD. |
| 2. 1D optimal transport | Keep-and-Slide is proved optimal on 1D screens (31.24%); 2D optimal transport is left open. |
| 3. Wide detector windows | Sorkin \|κ₃\| stays below 0.005 on wide windows (≥ 75 λ); tiny clipped windows inflate due to forced edge fold-back. |
| 4. Shot-stream ordering | Fixed batches use a deterministic golden-ratio stride; fresh-25 uses true i.i.d. draws; live disorder uses a 60-bit Feistel PRNG. |
| 5. Polarization & Bell | Mixed-polarization checks match basis norm weights (1,2,2); entanglement stays genuinely nonlocal at the shared emission root. |
| 6. Local gravity ball | Optical propagation is hollow 2D shells; the static 1/r field relaxes on a local R = 34 sparse ball with equal 1:1 GR coupling (no spinning black holes yet). |
| 7. Waveguide & pore series | Sub-wavelength cutoffs and circular Bessel beams are coded in whole-number polynomials — they do not self-emerge from empty bricks. |
| 8. Single-mode ceiling | Integer slit model caps at 8/π² ≈ 0.81 while Maxwell FDTD funnels up to 1.114 near corners; passive perpendicular polarization is idealized to T = 1. |
| 9. Massless photons only | Massive particles, spin-1/2 electrons, Aharonov–Bohm phases, lasers, and rippling gravitational waves are outside this first paper. |

---

## Code, Data, and Formal Verification Availability

All code, 10 reproducible datasets, 90 Lean 4 proofs, Z3 overflow scripts, and standalone C99 Maxwell wave solvers are MIT-licensed and archived on Zenodo ([10.5281/zenodo.25764451](https://doi.org/10.5281/zenodo.25764451)), accompanying the published preprint ([10.5281/zenodo.25764573](https://doi.org/10.5281/zenodo.25764573)). For the full academic text, equations, and figure/animation generators, see [paper/main.pdf](../paper/main.pdf), [paper/main.tex](../paper/main.tex), [paper/make_arxiv_figures.py](../paper/make_arxiv_figures.py), and [scripts/make_visual_guide_anims.py](../scripts/make_visual_guide_anims.py).
