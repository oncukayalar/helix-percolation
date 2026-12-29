/-
  Unified Holographic Percolation — Machine-Checked Lean 4 Formal Proofs
  Zero external dependencies (pure Lean 4.35.0 core), zero sorry, zero custom axioms.
  Covers:
    1. Rule #0 (1-in = 1-out) pushforward & multi-hop ledger closure + zero-weight dark bins
    2. Keep-and-Slide TV lower bound (F1), exact attainment (F6), additive Null identity,
       and Midline Wall No-Go theorem (F4)
    3. HELIX-64b Gaussian-integer exact circle (717,777,104,200), symmetries, strict convexity,
       Galois twin-phasor break, Machin identity, and certified picoradian error bound
    4. Universal multi-hop Sorkin kappa_3 = 0 identity, L/6 holographic cube crossovers & identity,
       and exact 64-bit / 120-bit integer arithmetic bounds
-/

namespace UnifiedHolographic

/-! ## 1. Rule #0 Conservation & Multi-Hop Ledger Closure -/

structure PushforwardLedger where
  n_beam : Nat
  n_refl : Nat
  n_blocked : Nat
  n_tx : Nat
  n_detected : Nat
  n_rejected : Nat
  n_stuck : Nat
  n_outside : Nat

def PushforwardLedger.Valid (l : PushforwardLedger) : Prop :=
  l.n_beam = l.n_refl + l.n_blocked + l.n_tx ∧
  l.n_detected + l.n_outside = l.n_tx ∧
  l.n_rejected = 0 ∧
  l.n_stuck = 0 ∧
  l.n_outside = 0

theorem pushforward_rule0_exact (l : PushforwardLedger) (h : l.Valid) :
    l.n_detected = l.n_tx ∧ l.n_beam = l.n_refl + l.n_blocked + l.n_detected := by
  rcases h with ⟨hb, hd, _, _, ho⟩
  omega

structure MultiHopLedger where
  n_beam : Nat
  n_refl : Nat
  n_blocked_barrier : Nat
  n_blocked_mid : Nat
  n_tx1 : Nat
  n_tx2 : Nat
  n_detected : Nat
  n_rejected : Nat
  n_stuck : Nat
  n_outside : Nat

def MultiHopLedger.Valid (l : MultiHopLedger) : Prop :=
  l.n_beam = l.n_refl + l.n_blocked_barrier + l.n_tx1 ∧
  l.n_tx1 = l.n_blocked_mid + l.n_tx2 ∧
  l.n_detected + l.n_outside = l.n_tx2 ∧
  l.n_rejected = 0 ∧
  l.n_stuck = 0 ∧
  l.n_outside = 0

theorem multihop_rule0_exact (l : MultiHopLedger) (h : l.Valid) :
    l.n_detected = l.n_tx2 ∧
    l.n_beam = l.n_refl + l.n_blocked_barrier + l.n_blocked_mid + l.n_detected := by
  rcases h with ⟨h1, h2, h3, _, _, ho⟩
  omega

theorem equal_slit_area_doubles (n : Nat) : n + n = 2 * n := by
  omega

theorem quota_div_mod_conservation (n w tot : Nat) :
    ((n * w) / tot) * tot + (n * w) % tot = n * w := by
  exact Nat.div_add_mod' (n * w) tot

theorem zero_weight_dark_bin_gets_zero (n tot : Nat) :
    (n * 0) / tot = 0 := by
  simp

/-! ## 2. Keep-and-Slide TV Optimality (F1, F6) & Midline Wall No-Go (F4) -/

structure TileCounts where
  qL : Int
  qR : Int
  qB : Int
  bL : Int
  bR : Int

def tileDisplaced (t : TileCounts) : Nat :=
  Int.natAbs (t.bL - t.qL) + Int.natAbs (t.bR - t.qR)

def tileResidual (t : TileCounts) : Nat :=
  Int.natAbs ((t.qL + t.qR) - t.qB)

theorem ks_pointwise_lower_bound (qL qR qB bL bR : Int) (hsum : bL + bR = qB) :
    Int.natAbs (bL - qL) + Int.natAbs (bR - qR) ≥ Int.natAbs ((qL + qR) - qB) := by
  omega

def sumDisplaced : List TileCounts → Nat
  | [] => 0
  | t :: ts => tileDisplaced t + sumDisplaced ts

def sumResidual : List TileCounts → Nat
  | [] => 0
  | t :: ts => tileResidual t + sumResidual ts

theorem ks_global_tv_lower_bound (tiles : List TileCounts)
    (h : ∀ t ∈ tiles, t.bL + t.bR = t.qB) :
    sumDisplaced tiles ≥ sumResidual tiles := by
  induction tiles with
  | nil => simp [sumDisplaced, sumResidual]
  | cons t ts ih =>
    have ht : t.bL + t.bR = t.qB := h t (by simp)
    have hts : ∀ u ∈ ts, u.bL + u.bR = u.qB := fun u hu => h u (by simp [hu])
    have hp := ks_pointwise_lower_bound t.qL t.qR t.qB t.bL t.bR ht
    have hi := ih hts
    simp [sumDisplaced, sumResidual, tileDisplaced, tileResidual]
    omega

theorem ks_sign_aligned_exact (qL qR qB bL bR : Int) (hsum : bL + bR = qB)
    (halign : (qB ≤ qL + qR ∧ bL ≤ qL ∧ bR ≤ qR) ∨ (qB ≥ qL + qR ∧ bL ≥ qL ∧ bR ≥ qR)) :
    Int.natAbs (bL - qL) + Int.natAbs (bR - qR) = Int.natAbs ((qL + qR) - qB) := by
  omega

theorem ks_null_zero_displaced (qL qR : Int) :
    Int.natAbs (qL - qL) + Int.natAbs (qR - qR) = 0 ∧
    Int.natAbs ((qL + qR) - (qL + qR)) = 0 := by
  omega

theorem ks_global_exact_attainment (tiles : List TileCounts)
    (hsum : ∀ t ∈ tiles, t.bL + t.bR = t.qB)
    (halign : ∀ t ∈ tiles,
      (t.qB ≤ t.qL + t.qR ∧ t.bL ≤ t.qL ∧ t.bR ≤ t.qR) ∨
      (t.qB ≥ t.qL + t.qR ∧ t.bL ≥ t.qL ∧ t.bR ≥ t.qR)) :
    sumDisplaced tiles = sumResidual tiles := by
  induction tiles with
  | nil => simp [sumDisplaced, sumResidual]
  | cons t ts ih =>
    have ht_s := hsum t (by simp)
    have ht_a := halign t (by simp)
    have hts_s : ∀ u ∈ ts, u.bL + u.bR = u.qB := fun u hu => hsum u (by simp [hu])
    have hts_a : ∀ u ∈ ts,
      (u.qB ≤ u.qL + u.qR ∧ u.bL ≤ u.qL ∧ u.bR ≤ u.qR) ∨
      (u.qB ≥ u.qL + u.qR ∧ u.bL ≥ u.qL ∧ u.bR ≥ u.qR) := fun u hu => halign u (by simp [hu])
    have hp := ks_sign_aligned_exact t.qL t.qR t.qB t.bL t.bR ht_s ht_a
    have hi := ih hts_s hts_a
    simp [sumDisplaced, sumResidual, tileDisplaced, tileResidual]
    omega

theorem midline_net_flux_zero (f_uv f_vu : Int) (hsym : f_uv = f_vu) :
    max 0 (f_uv - f_vu) = 0 := by
  omega

theorem midline_nocrossing_lower_bound (n qL_left qB_left : Int)
    (hmirror : qB_left = n) (hoverlap : qL_left < n) :
    Int.natAbs (qB_left - qL_left) ≥ Int.natAbs (n - qL_left) ∧
    Int.natAbs (qB_left - qL_left) > 0 := by
  omega

/-! ## 3. Gaussian Integers, Multi-Hop Sorkin Identity & HELIX-64b Exact Circle -/

structure GaussInt where
  re : Int
  im : Int
deriving DecidableEq, Repr

def gAdd (a b : GaussInt) : GaussInt := ⟨a.re + b.re, a.im + b.im⟩
def gNeg (a : GaussInt) : GaussInt := ⟨-a.re, -a.im⟩
def gConj (a : GaussInt) : GaussInt := ⟨a.re, -a.im⟩
def gMul (a b : GaussInt) : GaussInt := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def gQuarter (a : GaussInt) : GaussInt := ⟨-a.im, a.re⟩
def gDet (a b : GaussInt) : Int := a.re * b.im - a.im * b.re
def norm2 (a : GaussInt) : Int := a.re * a.re + a.im * a.im

theorem norm2_conj (a : GaussInt) : norm2 (gConj a) = norm2 a := by
  cases a with | mk r i =>
  simp [norm2, gConj, Int.neg_mul_neg]

theorem norm2_mul (a b : GaussInt) : norm2 (gMul a b) = norm2 a * norm2 b := by
  cases a with | mk x y =>
  cases b with | mk u v =>
  simp only [norm2, gMul]
  have h1 : (x * u - y * v) * (x * u - y * v) =
      x * x * (u * u) - 2 * (x * y * (u * v)) + y * y * (v * v) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have ha : x * u * (x * u) = x * x * (u * u) := by ac_rfl
    have hb : x * u * (y * v) = x * y * (u * v) := by ac_rfl
    have hc : y * v * (x * u) = x * y * (u * v) := by ac_rfl
    have hd : y * v * (y * v) = y * y * (v * v) := by ac_rfl
    rw [ha, hb, hc, hd]
    omega
  have h2 : (x * v + y * u) * (x * v + y * u) =
      x * x * (v * v) + 2 * (x * y * (u * v)) + y * y * (u * u) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have ha : x * v * (x * v) = x * x * (v * v) := by ac_rfl
    have hb : x * v * (y * u) = x * y * (u * v) := by ac_rfl
    have hc : y * u * (x * v) = x * y * (u * v) := by ac_rfl
    have hd : y * u * (y * u) = y * y * (u * u) := by ac_rfl
    rw [ha, hb, hc, hd]
    omega
  have h3 : (x * x + y * y) * (u * u + v * v) =
      x * x * (u * u) + x * x * (v * v) + y * y * (u * u) + y * y * (v * v) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    omega
  rw [h1, h2, h3]
  omega

theorem sorkin_kappa3_zero (a b c : GaussInt) :
    norm2 (gAdd (gAdd a b) c) - norm2 (gAdd a b) - norm2 (gAdd b c) - norm2 (gAdd a c) +
    norm2 a + norm2 b + norm2 c = 0 := by
  cases a with | mk ax ay =>
  cases b with | mk bx by_ =>
  cases c with | mk cx cy =>
  simp only [norm2, gAdd]
  have expand2 : ∀ p q : Int, (p + q) * (p + q) = p * p + 2 * (p * q) + q * q := by
    intro p q
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have hc : q * p = p * q := Int.mul_comm q p
    rw [hc]
    omega
  have expand3 : ∀ p q r : Int,
      (p + q + r) * (p + q + r) =
      p * p + q * q + r * r + 2 * (p * q) + 2 * (p * r) + 2 * (q * r) := by
    intro p q r
    rw [expand2 (p + q) r, expand2 p q]
    have hmul : (p + q) * r = p * r + q * r := Int.add_mul p q r
    rw [hmul]
    omega
  rw [expand3 ax bx cx, expand3 ay by_ cy,
      expand2 ax bx, expand2 ay by_,
      expand2 bx cx, expand2 by_ cy,
      expand2 ax cx, expand2 ay cy]
  omega

def helixGens : List GaussInt := [⟨29, 12⟩, ⟨5, 1⟩, ⟨61, 6⟩, ⟨61, 3⟩]
def helixNorm2 : Int := 717777104200

def applyGen (b : Nat) (idx : Nat) (acc : GaussInt) (g : GaussInt) : GaussInt :=
  let bit := (b >>> (3 - idx)) &&& 1
  let g' := if bit = 1 then g else gConj g
  gMul acc g'

def helixTick (c : Nat) : GaussInt :=
  let q := (c % 64) / 16
  let b := c % 16
  let z0 : GaussInt := ⟨1, 1⟩
  let z1 := applyGen b 0 z0 ⟨29, 12⟩
  let z2 := applyGen b 1 z1 ⟨5, 1⟩
  let z3 := applyGen b 2 z2 ⟨61, 6⟩
  let z4 := applyGen b 3 z3 ⟨61, 3⟩
  match q with
  | 0 => z4
  | 1 => gQuarter z4
  | 2 => gNeg z4
  | _ => gNeg (gQuarter z4)

def helix64List : List GaussInt :=
  (List.range 64).map helixTick

def sumRe : List GaussInt → Int
  | [] => 0
  | z :: zs => z.re + sumRe zs

def sumIm : List GaussInt → Int
  | [] => 0
  | z :: zs => z.im + sumIm zs

def sumRe2 : List GaussInt → Int
  | [] => 0
  | z :: zs => z.re * z.re + sumRe2 zs

def sumIm2 : List GaussInt → Int
  | [] => 0
  | z :: zs => z.im * z.im + sumIm2 zs

def sumReIm : List GaussInt → Int
  | [] => 0
  | z :: zs => z.re * z.im + sumReIm zs

theorem helix64_on_exact_circle :
    (List.range 64).all (fun c => norm2 (helixTick c) == helixNorm2) = true := by
  decide

theorem helix64_quarter_turn :
    (List.range 64).all (fun c => helixTick ((c + 16) % 64) == gQuarter (helixTick c)) = true := by
  decide

theorem helix64_half_wave_flip :
    (List.range 64).all (fun c => helixTick ((c + 32) % 64) == gNeg (helixTick c)) = true := by
  decide

theorem helix64_mirror :
    (List.range 64).all (fun c => helixTick (63 - c) == gConj (helixTick c)) = true := by
  decide

theorem helix64_strictly_convex_ccw :
    (List.range 64).all (fun c => gDet (helixTick c) (helixTick ((c + 1) % 64)) > 0) = true := by
  decide

theorem helix64_zero_dc :
    sumRe helix64List = 0 ∧ sumIm helix64List = 0 := by
  decide

theorem helix64_isotropic_second_moment :
    sumRe2 helix64List = 32 * helixNorm2 ∧
    sumIm2 helix64List = 32 * helixNorm2 ∧
    sumReIm helix64List = 0 := by
  decide

theorem helix64_breaks_galois_twin :
    norm2 (gAdd (helixTick 0) (helixTick 1)) = 2864180809360 ∧
    norm2 (gAdd (helixTick 0) (helixTick 31)) = 6741723664 ∧
    norm2 (gAdd (helixTick 0) (helixTick 1)) ≠ norm2 (gAdd (helixTick 0) (helixTick 31)) := by
  decide

def gPow : GaussInt → Nat → GaussInt
  | _, 0 => ⟨1, 0⟩
  | z, k + 1 => gMul (gPow z k) z

theorem machin_identity_exact :
    gMul (gPow ⟨5, 1⟩ 4) ⟨239, -1⟩ = ⟨114244, 114244⟩ := by
  decide

def helixCertifiedPrad : Int :=
  let scale : Int := 1000000000000
  let stepErr (g : GaussInt) (j : Nat) : Int :=
    let p := gPow g (2 ^ j)
    let x := p.re + p.im
    let y := p.im - p.re
    let ay := if y < 0 then -y else y
    (ay * scale) / ((2 ^ j : Int) * x) + 1
  stepErr ⟨29, 12⟩ 1 + stepErr ⟨5, 1⟩ 2 + stepErr ⟨61, 6⟩ 3 + stepErr ⟨61, 3⟩ 4

theorem helix64_angle_bound_sub_1p59_mrad :
    helixCertifiedPrad = 1587805045 ∧ helixCertifiedPrad ≤ 1588000000 := by
  decide

/-! ## 4. Holographic L / 6 Cube Crossovers & Exact 64/120-Bit Bounds -/

theorem holographic_crossovers :
    (3 ^ 3 = 27 ∧ 6 * 3 ^ 2 = 54 ∧ 3 ^ 3 - (3 - 2) ^ 3 = 26 ∧ (3 - 2) ^ 3 = 1) ∧
    (5 ^ 3 = 125 ∧ 6 * 5 ^ 2 = 150 ∧ 5 ^ 3 < 6 * 5 ^ 2) ∧
    (6 ^ 3 = 216 ∧ 6 * 6 ^ 2 = 216) ∧
    (7 ^ 3 = 343 ∧ 6 * 7 ^ 2 = 294 ∧ 7 ^ 3 > 6 * 7 ^ 2) ∧
    ((9 - 2) ^ 3 = 343 ∧ 9 ^ 3 - (9 - 2) ^ 3 = 386 ∧ (10 - 2) ^ 3 = 512 ∧ 10 ^ 3 - (10 - 2) ^ 3 = 488) ∧
    ((10 - 2) ^ 3 = 512 ∧ 6 * 10 ^ 2 = 600 ∧ (11 - 2) ^ 3 = 729 ∧ 6 * 11 ^ 2 = 726) := by
  decide

theorem holographic_poly_identity (L : Int) :
    6 * ((L - 2) * (L - 2) * (L - 2)) = (L - 6) * (6 * (L * L)) + 24 * (3 * L - 2) := by
  have hsq : (L - 2) * (L - 2) = L * L - 4 * L + 4 := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  have hc : (L - 2) * (L - 2) * (L - 2) = L * L * L - 6 * (L * L) + 12 * L - 8 := by
    rw [hsq, Int.mul_sub, Int.add_mul, Int.sub_mul]
    rw [Int.add_mul, Int.sub_mul]
    have h1 : L * L * L = L * L * L := rfl
    have h2 : 4 * L * L = 4 * (L * L) := Int.mul_assoc 4 L L
    rw [h2]
    omega
  have hr : (L - 6) * (6 * (L * L)) = 6 * (L * L * L) - 36 * (L * L) := by
    rw [Int.sub_mul]
    have hm : L * (6 * (L * L)) = 6 * (L * L * L) := by ac_rfl
    rw [hm]
    omega
  rw [hc, hr]
  omega

theorem rmax_isqrt64_exact :
    (3037000499 : Int) * 3037000499 ≤ 2 ^ 63 - 1 ∧
    (3037000500 : Int) * 3037000500 > 2 ^ 63 - 1 := by
  decide

theorem helix64_4096_ports_fits_i64 :
    (4096 : Int) * 64 * 1024 * 847218 < 2 ^ 59 := by
  decide

theorem norm2_limbs60_algebraic (ax ay : Nat) (hax : ax < 2 ^ 59) (hay : ay < 2 ^ 59) :
    let m30 := 2 ^ 30
    let ax_lo := ax % m30
    let ax_hi := ax / m30
    let ay_lo := ay % m30
    let ay_hi := ay / m30
    let mid := 2 * (ax_hi * ax_lo + ay_hi * ay_lo)
    (ax_hi * ax_hi + ay_hi * ay_hi) * (m30 * m30) + mid * m30 + (ax_lo * ax_lo + ay_lo * ay_lo) =
    ax * ax + ay * ay ∧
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

end UnifiedHolographic
