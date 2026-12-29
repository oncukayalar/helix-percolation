/-
  Unified Holographic Percolation (Milestone U7a) — Spin-1 Polarization, Quantum Eraser,
  Two-Photon HOM & Entangled Bell/CHSH Machine-Checked Lean 4.35.0 Proofs.
  Zero external dependencies (pure Lean 4.35.0 core), zero sorry, zero custom axioms,
  zero native_decide.
-/

namespace UnifiedSpin1Bell

/-! ## 0. Gaussian Integers & Exact Ring Helpers -/

structure GaussInt where
  re : Int
  im : Int
deriving DecidableEq, Repr

def gAdd (a b : GaussInt) : GaussInt := ⟨a.re + b.re, a.im + b.im⟩
def gNeg (a : GaussInt) : GaussInt := ⟨-a.re, -a.im⟩
def gScale (s : Int) (a : GaussInt) : GaussInt := ⟨s * a.re, s * a.im⟩
def gQuarter (a : GaussInt) : GaussInt := ⟨-a.im, a.re⟩
def gMul (a b : GaussInt) : GaussInt := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def norm2 (a : GaussInt) : Int := a.re * a.re + a.im * a.im

private theorem sq_add (p q : Int) :
    (p + q) * (p + q) = p * p + 2 * (p * q) + q * q := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have hc : q * p = p * q := Int.mul_comm q p
  rw [hc]
  omega

private theorem sq_sub (p q : Int) :
    (p - q) * (p - q) = p * p - 2 * (p * q) + q * q := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have hc : q * p = p * q := Int.mul_comm q p
  rw [hc]
  omega

private theorem sq_scale (s x : Int) :
    (s * x) * (s * x) = (s * s) * (x * x) := by
  ac_rfl

private theorem sq_sub_add (x y u v : Int) :
    (u * x + v * y) * (u * x + v * y) + ((-v) * x + u * y) * ((-v) * x + u * y) =
    (u * u + v * v) * (x * x + y * y) := by
  rw [sq_add (u * x) (v * y), sq_add ((-v) * x) (u * y)]
  have h1 : (u * x) * (u * x) = u * u * (x * x) := by ac_rfl
  have h2 : (v * y) * (v * y) = v * v * (y * y) := by ac_rfl
  have h3 : (u * x) * (v * y) = u * v * (x * y) := by ac_rfl
  have h4 : ((-v) * x) * ((-v) * x) = v * v * (x * x) := by
    have hn : (-v) * (-v) = v * v := Int.neg_mul_neg v v
    calc ((-v) * x) * ((-v) * x) = ((-v) * (-v)) * (x * x) := by ac_rfl
      _ = v * v * (x * x) := by rw [hn]
  have h5 : (u * y) * (u * y) = u * u * (y * y) := by ac_rfl
  have h6 : ((-v) * x) * (u * y) = -(u * v * (x * y)) := by
    have ha : (v * x) * (u * y) = u * v * (x * y) := by ac_rfl
    have hb : (-(v * x)) * (u * y) = -((v * x) * (u * y)) := Int.neg_mul _ _
    have hc : (-v) * x = -(v * x) := Int.neg_mul v x
    rw [hc, hb, ha]
  have hr : (u * u + v * v) * (x * x + y * y) =
      u * u * (x * x) + u * u * (y * y) + v * v * (x * x) + v * v * (y * y) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  rw [h1, h2, h3, h4, h5, h6, hr]
  omega

private theorem sq_expand3 (p q r : Int) :
    (p + q + r) * (p + q + r) =
    p * p + q * q + r * r + 2 * (p * q) + 2 * (p * r) + 2 * (q * r) := by
  rw [sq_add (p + q) r, sq_add p q, Int.add_mul p q r]
  omega

private theorem scalar_sorkin_k3_zero (a b c : GaussInt) :
    norm2 (gAdd (gAdd a b) c) - norm2 (gAdd a b) - norm2 (gAdd b c) - norm2 (gAdd a c) +
    norm2 a + norm2 b + norm2 c = 0 := by
  cases a with | mk ax ay =>
  cases b with | mk bx by_ =>
  cases c with | mk cx cy =>
  simp only [norm2, gAdd]
  rw [sq_expand3 ax bx cx, sq_expand3 ay by_ cy,
      sq_add ax bx, sq_add ay by_,
      sq_add bx cx, sq_add by_ cy,
      sq_add ax cx, sq_add ay cy]
  omega

/-! ## 1. Closed Rule #0 Ledgers & Loophole Pair-Loss Theorem -/

structure PolarizerChainLedger where
  n_beam : Nat
  n_refl : Nat
  n_blocked_barrier : Nat
  n_blocked_pol1 : Nat
  n_blocked_pol2 : Nat
  n_tx_barrier : Nat
  n_tx_pol1 : Nat
  n_detected : Nat
  n_rejected : Nat
  n_stuck : Nat

def PolarizerChainLedger.Valid (l : PolarizerChainLedger) : Prop :=
  l.n_beam = l.n_refl + l.n_blocked_barrier + l.n_tx_barrier ∧
  l.n_tx_barrier = l.n_blocked_pol1 + l.n_tx_pol1 ∧
  l.n_tx_pol1 = l.n_blocked_pol2 + l.n_detected ∧
  l.n_rejected = 0 ∧
  l.n_stuck = 0

theorem polarizer_chain_rule0_exact (l : PolarizerChainLedger) (h : l.Valid) :
    l.n_beam = l.n_refl + l.n_blocked_barrier + l.n_blocked_pol1 + l.n_blocked_pol2 + l.n_detected ∧
    l.n_rejected = 0 := by
  rcases h with ⟨h1, h2, h3, hr, _⟩
  omega

structure PBSTwoPortLedger where
  n_beam : Nat
  n_refl : Nat
  n_blocked_barrier : Nat
  n_tx : Nat
  n_det_plus : Nat
  n_det_minus : Nat
  n_rejected : Nat
  n_stuck : Nat

def PBSTwoPortLedger.Valid (l : PBSTwoPortLedger) : Prop :=
  l.n_beam = l.n_refl + l.n_blocked_barrier + l.n_tx ∧
  l.n_det_plus + l.n_det_minus = l.n_tx ∧
  l.n_rejected = 0 ∧
  l.n_stuck = 0

theorem pbs_two_port_beam_closure (l : PBSTwoPortLedger) (h : l.Valid) :
    l.n_beam = l.n_refl + l.n_blocked_barrier + l.n_det_plus + l.n_det_minus := by
  rcases h with ⟨h1, h2, _, _⟩
  omega

theorem loophole_rejection_strictly_reduces_kept_pairs
    (n_emitted n_kept n_rejected : Nat)
    (hsum : n_emitted = n_kept + n_rejected)
    (hdrop : n_rejected > 0) :
    n_kept < n_emitted := by
  omega

/-! ## 2. PBS Conservation, Cross-Term Erasure, QWP & HWP -/

theorem pbs_lagrange_brahmagupta_conservation (u v : Int) (psiH psiV : GaussInt) :
    norm2 (gAdd (gScale u psiH) (gScale v psiV)) +
    norm2 (gAdd (gScale (-v) psiH) (gScale u psiV)) =
    (u * u + v * v) * (norm2 psiH + norm2 psiV) := by
  cases psiH with | mk ph qh =>
  cases psiV with | mk pv qv =>
  simp only [norm2, gAdd, gScale]
  have hre := sq_sub_add ph pv u v
  have him := sq_sub_add qh qv u v
  have hl : (u * ph + v * pv) * (u * ph + v * pv) + (-v * ph + u * pv) * (-v * ph + u * pv) +
      ((u * qh + v * qv) * (u * qh + v * qv) + (-v * qh + u * qv) * (-v * qh + u * qv)) =
      (u * u + v * v) * (ph * ph + pv * pv) + (u * u + v * v) * (qh * qh + qv * qv) := by
    rw [hre, him]
  have hr : (u * u + v * v) * (ph * ph + pv * pv) + (u * u + v * v) * (qh * qh + qv * qv) =
      (u * u + v * v) * (ph * ph + qh * qh + (pv * pv + qv * qv)) := by
    rw [← Int.mul_add]
    have hsum : ph * ph + pv * pv + (qh * qh + qv * qv) = ph * ph + qh * qh + (pv * pv + qv * qv) := by
      omega
    rw [hsum]
  omega

theorem spin1_orthogonal_vs_parallel_cross_term (psiL psiR : GaussInt) :
    norm2 (gAdd psiL psiR) - (norm2 psiL + norm2 psiR) =
    2 * (psiL.re * psiR.re + psiL.im * psiR.im) := by
  cases psiL with | mk lx ly =>
  cases psiR with | mk rx ry =>
  simp only [norm2, gAdd]
  rw [sq_add lx rx, sq_add ly ry]
  omega

theorem quantum_eraser_exact_complementarity (psiL psiR : GaussInt) :
    norm2 (gAdd psiL psiR) + norm2 (gAdd (gNeg psiL) psiR) = 2 * (norm2 psiL + norm2 psiR) ∧
    (psiL = psiR → norm2 (gAdd psiL psiR) = 4 * norm2 psiL ∧ norm2 (gAdd (gNeg psiL) psiR) = 0) := by
  constructor
  · cases psiL with | mk lx ly =>
    cases psiR with | mk rx ry =>
    simp only [norm2, gAdd, gNeg]
    rw [sq_add lx rx, sq_add ly ry, sq_add (-lx) rx, sq_add (-ly) ry]
    have hx1 : (-lx) * (-lx) = lx * lx := Int.neg_mul_neg lx lx
    have hy1 : (-ly) * (-ly) = ly * ly := Int.neg_mul_neg ly ly
    have hx2 : (-lx) * rx = -(lx * rx) := Int.neg_mul lx rx
    have hy2 : (-ly) * ry = -(ly * ry) := Int.neg_mul ly ry
    rw [hx1, hy1, hx2, hy2]
    omega
  · intro heq
    rw [heq]
    cases psiR with | mk rx ry =>
    simp only [norm2, gAdd, gNeg]
    rw [sq_add rx rx, sq_add ry ry]
    omega

theorem qwp_circular_angle_invariance (u v : Int) (psiH : GaussInt) :
    let psiV := gQuarter psiH
    norm2 (gAdd (gScale u psiH) (gScale v psiV)) = (u * u + v * v) * norm2 psiH ∧
    norm2 (gAdd (gScale (-v) psiH) (gScale u psiV)) = (u * u + v * v) * norm2 psiH := by
  cases psiH with | mk p q =>
  constructor
  · simp only [norm2, gAdd, gScale, gQuarter]
    rw [sq_add (u * p) (v * (-q)), sq_add (u * q) (v * p)]
    have h1 : (u * p) * (u * p) = u * u * (p * p) := by ac_rfl
    have h2 : (v * (-q)) * (v * (-q)) = v * v * (q * q) := by
      have hn : (-q) * (-q) = q * q := Int.neg_mul_neg q q
      calc (v * (-q)) * (v * (-q)) = (v * v) * ((-q) * (-q)) := by ac_rfl
        _ = v * v * (q * q) := by rw [hn]
    have h3 : (u * p) * (v * (-q)) = -(u * v * (p * q)) := by
      rw [Int.mul_neg v q, Int.mul_neg]
      have ha : (u * p) * (v * q) = u * v * (p * q) := by ac_rfl
      rw [ha]
    have h4 : (u * q) * (u * q) = u * u * (q * q) := by ac_rfl
    have h5 : (v * p) * (v * p) = v * v * (p * p) := by ac_rfl
    have h6 : (u * q) * (v * p) = u * v * (p * q) := by ac_rfl
    have hr : (u * u + v * v) * (p * p + q * q) =
        u * u * (p * p) + u * u * (q * q) + v * v * (p * p) + v * v * (q * q) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      omega
    rw [h1, h2, h3, h4, h5, h6, hr]
    omega
  · simp only [norm2, gAdd, gScale, gQuarter]
    rw [sq_add ((-v) * p) (u * (-q)), sq_add ((-v) * q) (u * p)]
    have h1 : ((-v) * p) * ((-v) * p) = v * v * (p * p) := by
      have hn : (-v) * (-v) = v * v := Int.neg_mul_neg v v
      calc ((-v) * p) * ((-v) * p) = ((-v) * (-v)) * (p * p) := by ac_rfl
        _ = v * v * (p * p) := by rw [hn]
    have h2 : (u * (-q)) * (u * (-q)) = u * u * (q * q) := by
      have hn : (-q) * (-q) = q * q := Int.neg_mul_neg q q
      calc (u * (-q)) * (u * (-q)) = (u * u) * ((-q) * (-q)) := by ac_rfl
        _ = u * u * (q * q) := by rw [hn]
    have h3 : ((-v) * p) * (u * (-q)) = u * v * (p * q) := by
      rw [Int.neg_mul v p, Int.mul_neg u q, Int.neg_mul_neg]
      ac_rfl
    have h4 : ((-v) * q) * ((-v) * q) = v * v * (q * q) := by
      have hn : (-v) * (-v) = v * v := Int.neg_mul_neg v v
      calc ((-v) * q) * ((-v) * q) = ((-v) * (-v)) * (q * q) := by ac_rfl
        _ = v * v * (q * q) := by rw [hn]
    have h5 : (u * p) * (u * p) = u * u * (p * p) := by ac_rfl
    have h6 : ((-v) * q) * (u * p) = -(u * v * (p * q)) := by
      rw [Int.neg_mul v q, Int.neg_mul]
      have ha : (v * q) * (u * p) = u * v * (p * q) := by ac_rfl
      rw [ha]
    have hr : (u * u + v * v) * (p * p + q * q) =
        u * u * (p * p) + u * u * (q * q) + v * v * (p * p) + v * v * (q * q) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      omega
    rw [h1, h2, h3, h4, h5, h6, hr]
    omega

theorem two_qwp_equals_hwp_extinction (z : GaussInt) :
    gQuarter (gQuarter z) = gNeg z ∧ norm2 (gAdd z (gQuarter (gQuarter z))) = 0 := by
  cases z with | mk p q =>
  constructor
  · simp [gQuarter, gNeg]
  · simp [gQuarter, gAdd, norm2, Int.add_right_neg]

/-! ## 3. Vector Sorkin k3 = 0 & Kernel-Matched Two-Photon HOM Conservation/Exclusion -/

theorem vector_sorkin_kappa3_zero (aH aV bH bV cH cV : GaussInt) :
    let vI (h v : GaussInt) := norm2 h + norm2 v
    vI (gAdd (gAdd aH bH) cH) (gAdd (gAdd aV bV) cV)
    - vI (gAdd aH bH) (gAdd aV bV)
    - vI (gAdd bH cH) (gAdd bV cV)
    - vI (gAdd aH cH) (gAdd aV cV)
    + vI aH aV + vI bH bV + vI cH cV = 0 := by
  dsimp only
  have hH := scalar_sorkin_k3_zero aH bH cH
  have hV := scalar_sorkin_k3_zero aV bV cV
  omega

theorem hom_kernel_four_port_norm_conservation
    (p1 p2 : GaussInt) (c s d : Int) (hpyth : c * c + s * s = d * d) :
    let sb := gScale c (gAdd p1 p2)
    let op := gScale c (gAdd p1 (gNeg p2))
    let inc := s * s * (norm2 p1 + norm2 p2)
    2 * (norm2 sb + inc) + 2 * (norm2 op + inc) = 4 * (d * d) * (norm2 p1 + norm2 p2) := by
  cases p1 with | mk a b =>
  cases p2 with | mk x y =>
  simp only [norm2, gScale, gAdd, gNeg]
  have hsum :
      (c * (a + x)) * (c * (a + x)) + (c * (b + y)) * (c * (b + y)) +
      ((c * (a + -x)) * (c * (a + -x)) + (c * (b + -y)) * (c * (b + -y))) =
      2 * (c * c) * ((a * a + b * b) + (x * x + y * y)) := by
    rw [sq_scale c (a + x), sq_scale c (b + y), sq_scale c (a + -x), sq_scale c (b + -y)]
    rw [sq_add a x, sq_add b y, sq_add a (-x), sq_add b (-y)]
    have hx1 : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    have hy1 : (-y) * (-y) = y * y := Int.neg_mul_neg y y
    have hx2 : a * (-x) = -(a * x) := Int.mul_neg a x
    have hy2 : b * (-y) = -(b * y) := Int.mul_neg b y
    rw [hx1, hy1, hx2, hy2]
    have hd1 : (c * c) * ((a * a + b * b) + (x * x + y * y)) =
        c * c * (a * a) + c * c * (b * b) + c * c * (x * x) + c * c * (y * y) := by
      rw [Int.mul_add, Int.mul_add, Int.mul_add]
      omega
    have hl1 : c * c * (a * a + 2 * (a * x) + x * x) + c * c * (b * b + 2 * (b * y) + y * y) +
        (c * c * (a * a + 2 * -(a * x) + x * x) + c * c * (b * b + 2 * -(b * y) + y * y)) =
        2 * (c * c * (a * a) + c * c * (b * b) + c * c * (x * x) + c * c * (y * y)) := by
      repeat rw [Int.mul_add]
      repeat rw [Int.mul_neg]
      omega
    rw [hl1, ← hd1]
    rw [Int.mul_assoc 2 (c * c)]
  have hd2 : 4 * (d * d) * (a * a + b * b + (x * x + y * y)) =
      4 * (c * c) * (a * a + b * b + (x * x + y * y)) +
      4 * (s * s) * (a * a + b * b + (x * x + y * y)) := by
    rw [← hpyth]
    rw [Int.mul_add 4 (c * c) (s * s), Int.add_mul (4 * (c * c)) (4 * (s * s))]
  rw [hd2]
  have hs : 4 * (c * c * (a * a + b * b + (x * x + y * y))) =
      2 * (2 * (c * c) * (a * a + b * b + (x * x + y * y))) := by
    rw [Int.mul_assoc 2 (c * c), ← Int.mul_assoc 2 2]
    rfl
  have hc1 : 4 * (c * c) * (a * a + b * b + (x * x + y * y)) =
      4 * (c * c * (a * a + b * b + (x * x + y * y))) := Int.mul_assoc _ _ _
  have hs1 : 4 * (s * s) * (a * a + b * b + (x * x + y * y)) =
      4 * (s * s * (a * a + b * b + (x * x + y * y))) := Int.mul_assoc _ _ _
  rw [hc1, hs1, hs]
  omega

theorem hom_identical_modes_full_boson_and_fermion_exclusion
    (t : Nat → GaussInt) (x1 x2 : Nat) (c : Int) :
    let p1 := gMul (t x1) (t x2)
    let p2 := gMul (t x2) (t x1)
    gScale c (gAdd p1 (gNeg p2)) = ⟨0, 0⟩ := by
  dsimp only
  cases hx1 : t x1 with | mk a b =>
  cases hx2 : t x2 with | mk d e =>
  simp only [gScale, gAdd, gNeg, gMul]
  have hre : a * d - b * e + -(d * a - e * b) = 0 := by
    have h1 : d * a = a * d := Int.mul_comm d a
    have h2 : e * b = b * e := Int.mul_comm e b
    rw [h1, h2]
    omega
  have him : a * e + b * d + -(d * b + e * a) = 0 := by
    have h1 : d * b = b * d := Int.mul_comm d b
    have h2 : e * a = a * e := Int.mul_comm e a
    rw [h1, h2]
    omega
  rw [hre, him]
  simp

/-! ## 4. Derived Bell/CHSH Analyzers, Tilted-State No-Signaling & Pre-Bounds -/

def bellWSame (ua va ub vb : Int) : Int :=
  (ua * ub + va * vb) * (ua * ub + va * vb)

def bellWDiff (ua va ub vb : Int) : Int :=
  (ua * vb - va * ub) * (ua * vb - va * ub)

theorem bell_phi_plus_exact_nosignaling (ua va ub vb : Int) :
    bellWSame ua va ub vb + bellWDiff ua va ub vb =
    (ua * ua + va * va) * (ub * ub + vb * vb) := by
  simp only [bellWSame, bellWDiff]
  have h := sq_sub_add ua va ub vb
  have h1 : (ub * ua + vb * va) = (ua * ub + va * vb) := by
    rw [Int.mul_comm ub ua, Int.mul_comm vb va]
  have h2 : (-vb * ua + ub * va) = -(ua * vb - va * ub) := by
    have ha : (-vb) * ua = -(ua * vb) := by rw [Int.neg_mul, Int.mul_comm vb ua]
    have hb : ub * va = va * ub := Int.mul_comm ub va
    rw [ha, hb]
    omega
  rw [h1, h2, Int.neg_mul_neg] at h
  have hc : (ub * ub + vb * vb) * (ua * ua + va * va) =
      (ua * ua + va * va) * (ub * ub + vb * vb) := Int.mul_comm _ _
  omega

theorem tilted_entangled_state_exact_nosignaling (a b ua va ub vb : Int) :
    (a * ua * ub + b * va * vb) * (a * ua * ub + b * va * vb) +
    (a * ua * vb - b * va * ub) * (a * ua * vb - b * va * ub) =
    ((a * ua) * (a * ua) + (b * va) * (b * va)) * (ub * ub + vb * vb) := by
  have h := bell_phi_plus_exact_nosignaling (a * ua) (b * va) ub vb
  simpa [bellWSame, bellWDiff] using h

def lhvSigns : List Int := [-1, 1]

theorem bell_chsh_analyzers_derive_478_169 :
    let e00n := bellWSame 1 0 12 5 - bellWDiff 1 0 12 5
    let e00d := bellWSame 1 0 12 5 + bellWDiff 1 0 12 5
    let e01n := bellWSame 1 0 12 (-5) - bellWDiff 1 0 12 (-5)
    let e01d := bellWSame 1 0 12 (-5) + bellWDiff 1 0 12 (-5)
    let e10n := bellWSame 1 1 12 5 - bellWDiff 1 1 12 5
    let e10d := bellWSame 1 1 12 5 + bellWDiff 1 1 12 5
    let e11n := bellWSame 1 1 12 (-5) - bellWDiff 1 1 12 (-5)
    let e11d := bellWSame 1 1 12 (-5) + bellWDiff 1 1 12 (-5)
    (e00n = 119 ∧ e00d = 169) ∧
    (e01n = 119 ∧ e01d = 169) ∧
    (e10n = 240 ∧ e10d = 338) ∧
    (e11n = -240 ∧ e11d = 338) ∧
    (2 * e00n + 2 * e01n + e10n - e11n = 2 * 478) ∧
    (478 > 2 * 169) ∧
    (478 * 478 < 8 * 169 * 169) ∧
    (lhvSigns.all fun a0 =>
      lhvSigns.all fun a1 =>
        lhvSigns.all fun b0 =>
          lhvSigns.all fun b1 =>
            Int.natAbs (a0 * b0 + a0 * b1 + a1 * b0 - a1 * b1) ≤ 2) = true := by
  decide

theorem spin1_pbs_prebound_fits_limb60
    (au av aph apv : Nat)
    (hu : au ≤ 256) (hv : av ≤ 256)
    (hph : aph ≤ 2 ^ 48) (hpv : apv ≤ 2 ^ 48) :
    au * aph + av * apv < 2 ^ 59 := by
  have h1 : au * aph ≤ 256 * 2 ^ 48 := Nat.mul_le_mul hu hph
  have h2 : av * apv ≤ 256 * 2 ^ 48 := Nat.mul_le_mul hv hpv
  have h3 : 256 * 2 ^ 48 + 256 * 2 ^ 48 < 2 ^ 59 := by decide
  omega

theorem norm2_limb60_exact (ax ay : Nat) (hax : ax < 2 ^ 59) (hay : ay < 2 ^ 59) :
    let m30 := 2 ^ 30
    let ax_hi := ax / m30
    let ax_lo := ax % m30
    let ay_hi := ay / m30
    let ay_lo := ay % m30
    (ax_hi * ax_hi + ay_hi * ay_hi) * (m30 * m30) +
    2 * (ax_hi * ax_lo + ay_hi * ay_lo) * m30 +
    (ax_lo * ax_lo + ay_lo * ay_lo) = ax * ax + ay * ay ∧
    ax * ax + ay * ay < 2 ^ 119 := by
  have expand_sq : ∀ (p q r : Nat),
      (p * r + q) * (p * r + q) = p * p * (r * r) + 2 * (p * q * r) + q * q := by
    intro p q r
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    have h1 : p * r * (p * r) = p * p * (r * r) := by ac_rfl
    have h2 : p * r * q = p * q * r := by ac_rfl
    have h3 : q * (p * r) = p * q * r := by ac_rfl
    rw [h1, h2, h3]
    omega
  have recon : ∀ (p1 q1 p2 q2 r : Nat),
      (p1 * p1 + p2 * p2) * (r * r) + 2 * (p1 * q1 + p2 * q2) * r + (q1 * q1 + q2 * q2) =
      (p1 * r + q1) * (p1 * r + q1) + (p2 * r + q2) * (p2 * r + q2) := by
    intro p1 q1 p2 q2 r
    rw [expand_sq p1 q1 r, expand_sq p2 q2 r]
    have hm1 : (p1 * p1 + p2 * p2) * (r * r) = p1 * p1 * (r * r) + p2 * p2 * (r * r) :=
      Nat.add_mul _ _ _
    have hm2 : 2 * (p1 * q1 + p2 * q2) * r = 2 * (p1 * q1 * r) + 2 * (p2 * q2 * r) := by
      rw [Nat.mul_add, Nat.add_mul, Nat.mul_assoc 2 (p1 * q1) r, Nat.mul_assoc 2 (p2 * q2) r]
    rw [hm1, hm2]
    omega
  constructor
  · have hx : ax = ax / 2 ^ 30 * 2 ^ 30 + ax % 2 ^ 30 := (Nat.div_add_mod' ax (2 ^ 30)).symm
    have hy : ay = ay / 2 ^ 30 * 2 ^ 30 + ay % 2 ^ 30 := (Nat.div_add_mod' ay (2 ^ 30)).symm
    have hrec := recon (ax / 2 ^ 30) (ax % 2 ^ 30) (ay / 2 ^ 30) (ay % 2 ^ 30) (2 ^ 30)
    have h1 : ax * ax = (ax / 2 ^ 30 * 2 ^ 30 + ax % 2 ^ 30) * (ax / 2 ^ 30 * 2 ^ 30 + ax % 2 ^ 30) :=
      congrArg (fun t => t * t) hx
    have h2 : ay * ay = (ay / 2 ^ 30 * 2 ^ 30 + ay % 2 ^ 30) * (ay / 2 ^ 30 * 2 ^ 30 + ay % 2 ^ 30) :=
      congrArg (fun t => t * t) hy
    exact hrec.trans (by rw [← h1, ← h2])
  · have hx2 : ax * ax < 2 ^ 59 * 2 ^ 59 := Nat.mul_lt_mul_of_lt_of_lt hax hax
    have hy2 : ay * ay < 2 ^ 59 * 2 ^ 59 := Nat.mul_lt_mul_of_lt_of_lt hay hay
    have hsum : ax * ax + ay * ay < 2 ^ 59 * 2 ^ 59 + 2 ^ 59 * 2 ^ 59 := Nat.add_lt_add hx2 hy2
    have hp : 2 ^ 59 * 2 ^ 59 + 2 ^ 59 * 2 ^ 59 = 2 ^ 119 := by decide
    exact hp ▸ hsum

end UnifiedSpin1Bell
