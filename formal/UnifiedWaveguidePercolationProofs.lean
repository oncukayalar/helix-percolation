/-
  Unified Holographic Percolation (Milestone U7c) — Live Per-Shot Sparse3DChordStage
  Bond Percolation, Mask-Independent Ambient Sorkin Exactness, Thick 3 l_P Waveguide
  Dispersion & Sub-Wavelength Cutoff, Hamilton Apportionment & Keep-and-Slide Balance,
  Masked 30-Bit Feistel Bijection, and AABB / Quota Safety Lean 4.35.0 Proofs.
  Zero external dependencies, zero sorry, zero custom axioms, zero native_decide,
  zero string literals, zero macro/elab/command directives.
-/

namespace UnifiedWaveguidePercolation

/-! ## 0. Exact Algebraic Structures & Helpers -/

structure GaussInt where
  re : Int
  im : Int
deriving DecidableEq, Repr

def gAdd (a b : GaussInt) : GaussInt := ⟨a.re + b.re, a.im + b.im⟩
def norm2 (a : GaussInt) : Int := a.re * a.re + a.im * a.im

structure WaveguideBarrierLedger where
  nBeam : Nat
  nRefl : Nat
  nBlocked : Nat
  nTx : Nat
  nDetected : Nat
  nDeleted : Nat
  nStuck : Nat
deriving DecidableEq, Repr

def ledgerClosed (L : WaveguideBarrierLedger) : Prop :=
  L.nBeam = L.nRefl + L.nBlocked + L.nTx ∧
  L.nDetected = L.nTx ∧
  L.nDeleted = 0 ∧
  L.nStuck = 0

private theorem sq_add (p q : Int) :
    (p + q) * (p + q) = p * p + 2 * (p * q) + q * q := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have hc : q * p = p * q := Int.mul_comm q p
  rw [hc]
  omega

private theorem sq_expand3 (p q r : Int) :
    (p + q + r) * (p + q + r) =
    p * p + q * q + r * r + 2 * (p * q) + 2 * (p * r) + 2 * (q * r) := by
  rw [sq_add (p + q) r, sq_add p q, Int.add_mul p q r]
  omega

private theorem norm2_sorkin_zero (a b c : GaussInt) :
    norm2 (gAdd (gAdd a b) c) - norm2 (gAdd a b) - norm2 (gAdd b c) - norm2 (gAdd a c) +
    norm2 a + norm2 b + norm2 c = 0 := by
  unfold norm2 gAdd
  dsimp only
  rw [sq_expand3 a.re b.re c.re, sq_expand3 a.im b.im c.im,
      sq_add a.re b.re, sq_add a.im b.im,
      sq_add b.re c.re, sq_add b.im c.im,
      sq_add a.re c.re, sq_add a.im c.im]
  omega

/-! ## 1. Rule #0 Ledger, 4x/0x Coherence, Hamilton Bounds & Keep-and-Slide Balance -/

theorem waveguide_barrier_ledger_rule0_closed
    (L : WaveguideBarrierLedger) (h : ledgerClosed L) :
    L.nBeam + L.nDeleted + L.nStuck = L.nRefl + L.nBlocked + L.nDetected ∧
    L.nDetected <= L.nBeam := by
  rcases h with ⟨hb, hd, hdel, hst⟩
  omega

theorem coherent_double_throat_peak_4x_and_null_0x (a : GaussInt) :
    norm2 (gAdd a a) = 4 * norm2 a ∧
    norm2 (gAdd a ⟨-a.re, -a.im⟩) = 0 ∧
    norm2 a + norm2 a = 2 * norm2 a := by
  unfold norm2 gAdd
  dsimp only
  rw [sq_add a.re a.re, sq_add a.im a.im]
  refine ⟨by omega, ?_, by omega⟩
  have hre : a.re + -a.re = 0 := by omega
  have him : a.im + -a.im = 0 := by omega
  rw [hre, him]
  simp

theorem hamilton_two_bin_floor_sum_and_remainder_bound
    (w1 w2 n : Nat) (hpos : w1 + w2 > 0) :
    let tot := w1 + w2
    let q1 := (n * w1) / tot
    let q2 := (n * w2) / tot
    q1 + q2 <= n ∧ n <= q1 + q2 + 1 := by
  dsimp only
  have hsum : n * w1 + n * w2 = n * (w1 + w2) := (Nat.mul_add n w1 w2).symm
  have hd1 := Nat.div_add_mod (n * w1) (w1 + w2)
  have hd2 := Nat.div_add_mod (n * w2) (w1 + w2)
  have hr1 : (n * w1) % (w1 + w2) < w1 + w2 := Nat.mod_lt (n * w1) hpos
  have hr2 : (n * w2) % (w1 + w2) < w1 + w2 := Nat.mod_lt (n * w2) hpos
  have hcomb : (w1 + w2) * ((n * w1) / (w1 + w2) + (n * w2) / (w1 + w2)) +
      ((n * w1) % (w1 + w2) + (n * w2) % (w1 + w2)) = (w1 + w2) * n := by
    rw [Nat.mul_add, Nat.mul_comm (w1 + w2) n]
    omega
  constructor
  · have hle : (w1 + w2) * ((n * w1) / (w1 + w2) + (n * w2) / (w1 + w2)) <= (w1 + w2) * n := by
      omega
    exact Nat.le_of_mul_le_mul_left hle hpos
  · have hlt : (w1 + w2) * n < (w1 + w2) * ((n * w1) / (w1 + w2) + (n * w2) / (w1 + w2) + 2) := by
      rw [Nat.mul_add]
      omega
    have hlt2 : n < (n * w1) / (w1 + w2) + (n * w2) / (w1 + w2) + 2 :=
      Nat.lt_of_mul_lt_mul_left hlt
    omega

theorem keep_and_slide_two_tile_deficit_equals_surplus
    (qSum0 qSum1 qJ0 qJ1 : Nat) (hbal : qSum0 + qSum1 = qJ0 + qJ1) :
    (qSum0 - Nat.min qSum0 qJ0) + (qSum1 - Nat.min qSum1 qJ1) =
    (qJ0 - Nat.min qSum0 qJ0) + (qJ1 - Nat.min qSum1 qJ1) := by
  have h0s : Nat.min qSum0 qJ0 <= qSum0 := Nat.min_le_left qSum0 qJ0
  have h1s : Nat.min qSum1 qJ1 <= qSum1 := Nat.min_le_left qSum1 qJ1
  have h0j : Nat.min qSum0 qJ0 <= qJ0 := Nat.min_le_right qSum0 qJ0
  have h1j : Nat.min qSum1 qJ1 <= qJ1 := Nat.min_le_right qSum1 qJ1
  omega

/-! ## 2. Mask-Independent Ambient Sorkin Exactness vs Series-Bond Violation -/

def clusterSubsetIntensity (mA mB mC : Bool) (clusters : List (GaussInt × GaussInt × GaussInt)) : Int :=
  clusters.foldl (fun acc t =>
    let za : GaussInt := if mA then t.1 else ⟨0, 0⟩
    let zb : GaussInt := if mB then t.2.1 else ⟨0, 0⟩
    let zc : GaussInt := if mC then t.2.2 else ⟨0, 0⟩
    acc + norm2 (gAdd (gAdd za zb) zc)) 0

private theorem clusterSubsetIntensity_cons (mA mB mC : Bool) (hd : GaussInt × GaussInt × GaussInt)
    (tl : List (GaussInt × GaussInt × GaussInt)) :
    clusterSubsetIntensity mA mB mC (hd :: tl) =
    norm2 (gAdd (gAdd (if mA then hd.1 else ⟨0, 0⟩) (if mB then hd.2.1 else ⟨0, 0⟩))
                (if mC then hd.2.2 else ⟨0, 0⟩)) +
    clusterSubsetIntensity mA mB mC tl := by
  unfold clusterSubsetIntensity
  have hshift : ∀ (es : List (GaussInt × GaussInt × GaussInt)) (init : Int),
      es.foldl (fun acc t =>
        acc + norm2 (gAdd (gAdd (if mA then t.1 else ⟨0, 0⟩) (if mB then t.2.1 else ⟨0, 0⟩))
                          (if mC then t.2.2 else ⟨0, 0⟩))) init =
      init + es.foldl (fun acc t =>
        acc + norm2 (gAdd (gAdd (if mA then t.1 else ⟨0, 0⟩) (if mB then t.2.1 else ⟨0, 0⟩))
                          (if mC then t.2.2 else ⟨0, 0⟩))) 0 := by
    intro es
    induction es with
    | nil =>
      intro init
      simp [List.foldl]
    | cons h t ih =>
      intro init
      simp only [List.foldl]
      have h1 := ih (init + norm2 (gAdd (gAdd (if mA then h.1 else ⟨0, 0⟩)
                                              (if mB then h.2.1 else ⟨0, 0⟩))
                                        (if mC then h.2.2 else ⟨0, 0⟩)))
      have h2 := ih (0 + norm2 (gAdd (gAdd (if mA then h.1 else ⟨0, 0⟩)
                                           (if mB then h.2.1 else ⟨0, 0⟩))
                                     (if mC then h.2.2 else ⟨0, 0⟩)))
      omega
  simp only [List.foldl]
  have hs := hshift tl (0 + norm2 (gAdd (gAdd (if mA then hd.1 else ⟨0, 0⟩)
                                              (if mB then hd.2.1 else ⟨0, 0⟩))
                                        (if mC then hd.2.2 else ⟨0, 0⟩)))
  omega

theorem ambient_cluster_sorkin_kappa3_zero
    (clusters : List (GaussInt × GaussInt × GaussInt)) :
    clusterSubsetIntensity true false false [(⟨1, 0⟩, ⟨0, 0⟩, ⟨0, 0⟩)] = 1 ∧
    clusterSubsetIntensity true true true clusters -
      clusterSubsetIntensity true true false clusters -
      clusterSubsetIntensity false true true clusters -
      clusterSubsetIntensity true false true clusters +
      clusterSubsetIntensity true false false clusters +
      clusterSubsetIntensity false true false clusters +
      clusterSubsetIntensity false false true clusters = 0 := by
  constructor
  · decide
  · induction clusters with
    | nil => rfl
    | cons hd tl ih =>
      simp only [clusterSubsetIntensity_cons, ite_true, Bool.false_eq_true, ite_false]
      have hz := norm2_sorkin_zero hd.1 hd.2.1 hd.2.2
      have h1 : gAdd (gAdd hd.1 hd.2.1) ⟨0, 0⟩ = gAdd hd.1 hd.2.1 := by
        cases hd.1; cases hd.2.1; unfold gAdd; simp
      have h2 : gAdd (gAdd ⟨0, 0⟩ hd.2.1) hd.2.2 = gAdd hd.2.1 hd.2.2 := by
        cases hd.2.1; cases hd.2.2; unfold gAdd; simp
      have h3 : gAdd (gAdd hd.1 ⟨0, 0⟩) hd.2.2 = gAdd hd.1 hd.2.2 := by
        cases hd.1; cases hd.2.2; unfold gAdd; simp
      have h4 : gAdd (gAdd hd.1 ⟨0, 0⟩) ⟨0, 0⟩ = hd.1 := by
        cases hd.1; unfold gAdd; simp
      have h5 : gAdd (gAdd ⟨0, 0⟩ hd.2.1) ⟨0, 0⟩ = hd.2.1 := by
        cases hd.2.1; unfold gAdd; simp
      have h6 : gAdd (gAdd ⟨0, 0⟩ ⟨0, 0⟩) hd.2.2 = hd.2.2 := by
        cases hd.2.2; unfold gAdd; simp
      rw [h1, h2, h3, h4, h5, h6]
      omega

theorem mask_dependent_series_bond_breaks_sorkin :
    let a : GaussInt := ⟨1, 0⟩
    let b : GaussInt := ⟨1, 0⟩
    let c : GaussInt := ⟨1, 0⟩
    let i012 := norm2 (gAdd (gAdd a b) c)
    let i01 := norm2 (gAdd a b)
    let i12 := norm2 (gAdd b c)
    let i02_incoh := norm2 a + norm2 c
    i012 - i01 - i12 - i02_incoh + norm2 a + norm2 b + norm2 c ≠ 0 := by
  decide

/-! ## 3. Bernoulli 1D Distance Decay & Masked 30-Bit Feistel Involution -/

theorem bernoulli_1d_coherence_distance_decay (p q d : Nat) :
    (p <= q → Nat.pow p (d + 1) <= Nat.pow p d * q) ∧
    (0 < p → p < q → Nat.pow p (d + 1) < Nat.pow p d * q) := by
  constructor
  · intro hp
    change p ^ (d + 1) <= p ^ d * q
    rw [Nat.pow_succ]
    exact Nat.mul_le_mul_left (p ^ d) hp
  · intro hp0 hpq
    change p ^ (d + 1) < p ^ d * q
    rw [Nat.pow_succ]
    exact Nat.mul_lt_mul_of_pos_left hpq (Nat.pow_pos hp0)

def m30 : Nat := 1073741824

def feistel30Step (lo hi fVal : Nat) : Nat × Nat :=
  (hi, Nat.xor lo (fVal % m30))

def feistel30Inv (lo1 hi1 fVal : Nat) : Nat × Nat :=
  (Nat.xor hi1 (fVal % m30), lo1)

theorem feistel30_masked_step_involution (lo hi fVal : Nat) :
    fVal % m30 < m30 ∧
    feistel30Inv (feistel30Step lo hi fVal).1 (feistel30Step lo hi fVal).2 fVal = (lo, hi) := by
  constructor
  · exact Nat.mod_lt fVal (by decide)
  · unfold feistel30Step feistel30Inv
    dsimp only
    have hx : Nat.xor (Nat.xor lo (fVal % m30)) (fVal % m30) = lo := by
      change (lo ^^^ (fVal % m30)) ^^^ (fVal % m30) = lo
      rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    rw [hx]

/-! ## 4. Thick 3 l_P Waveguide Dispersion, Cutoff Dichotomy & Circular Pores -/

theorem waveguide_dispersion_cutoff_dichotomy (twoA mLam : Nat) :
    let lhs := twoA * twoA
    let rhs := mLam * mLam
    (twoA > mLam → lhs > rhs) ∧ (twoA <= mLam → lhs <= rhs) := by
  dsimp only
  constructor
  · intro h
    by_cases hm : mLam = 0
    · subst hm
      simp only [Nat.mul_zero]
      exact Nat.mul_pos h h
    · have h1 : mLam * mLam < twoA * mLam := Nat.mul_lt_mul_of_pos_right h (by omega)
      have h2 : twoA * mLam < twoA * twoA := Nat.mul_lt_mul_of_pos_left h (by omega)
      exact Nat.lt_trans h1 h2
  · intro h
    exact Nat.mul_le_mul h h

theorem planck_pore_te11_tm01_cutoff_ordering :
    let cutDen := 1000000
    let te11 := 586067
    let tm01 := 765480
    let lam := 4
    te11 * lam < 26 * (cutDen / 10) ∧
    26 * (cutDen / 10) < tm01 * lam ∧
    te11 < tm01 := by
  decide

theorem evanescent_bounded_transmission_in_unit_interval (a b q20 : Nat) (hden : a * a + b * b > 0) :
    (q20 * (a * a)) / (a * a + b * b) <= q20 ∧
    (b = 0 → a > 0 → (q20 * (a * a)) / (a * a + b * b) = q20) := by
  constructor
  · have hle : q20 * (a * a) <= q20 * (a * a + b * b) :=
      Nat.mul_le_mul_left q20 (Nat.le_add_right (a * a) (b * b))
    have hd := Nat.div_le_div_right (c := a * a + b * b) hle
    rw [Nat.mul_div_cancel q20 hden] at hd
    exact hd
  · intro hb ha
    subst hb
    simp only [Nat.mul_zero, Nat.add_zero]
    exact Nat.mul_div_cancel q20 (Nat.mul_pos ha ha)

theorem fabry_perot_modal_coupling_le_one (k0 kz : Nat) :
    4 * k0 * kz <= (k0 + kz) * (k0 + kz) := by
  have hsq : ((k0 : Int) - kz) * ((k0 : Int) - kz) >= 0 := by
    by_cases h : (k0 : Int) >= kz
    · exact Int.mul_nonneg (by omega) (by omega)
    · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
  have hexp : ((k0 : Int) - kz) * ((k0 : Int) - kz) =
      (k0 : Int) * k0 - 2 * ((k0 : Int) * kz) + (kz : Int) * kz := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm (kz : Int) k0]
    omega
  have hsum : ((k0 : Int) + kz) * ((k0 : Int) + kz) =
      (k0 : Int) * k0 + 2 * ((k0 : Int) * kz) + (kz : Int) * kz :=
    sq_add (k0 : Int) (kz : Int)
  have h_int : (4 * (k0 : Int)) * (kz : Int) <= ((k0 : Int) + kz) * ((k0 : Int) + kz) := by
    have hmul : (4 * (k0 : Int)) * (kz : Int) = 4 * ((k0 : Int) * kz) := Int.mul_assoc 4 k0 kz
    omega
  exact_mod_cast h_int

/-! ## 5. Ticket-Quota Int64 Bound, Grazing Shadow, AABB Safety & L/6 Bound -/

theorem ticket_quota_product_and_grazing_ray_bounds
    (ticket mEntry xIn xDet wz dz a : Nat) :
    (ticket < 2 ^ 24 → mEntry <= 2 ^ 30 → ticket * mEntry < 2 ^ 54) ∧
    (xIn <= a → xIn * dz + xDet * wz > a * (wz + dz) → xDet * wz > a * wz) := by
  constructor
  · intro ht hm
    have h1 : ticket * mEntry < 2 ^ 24 * 2 ^ 30 := by
      have ha : ticket * mEntry <= ticket * 2 ^ 30 := Nat.mul_le_mul_left ticket hm
      have hb : ticket * 2 ^ 30 < 2 ^ 24 * 2 ^ 30 := Nat.mul_lt_mul_of_pos_right ht (by decide)
      exact Nat.lt_of_le_of_lt ha hb
    have hpow : 2 ^ 24 * 2 ^ 30 = 2 ^ 54 := by decide
    omega
  · intro hin hgt
    have hmul : xIn * dz <= a * dz := Nat.mul_le_mul_right dz hin
    rw [Nat.mul_add] at hgt
    omega

theorem aabb_cross_multiply_i64_safe (a b : Int)
    (ha : -((2 : Int) ^ 29) <= a ∧ a <= (2 : Int) ^ 29)
    (hb : -((2 : Int) ^ 29) <= b ∧ b <= (2 : Int) ^ 29) :
    -((2 : Int) ^ 58) <= a * b ∧ a * b <= (2 : Int) ^ 58 := by
  have hlim : (2 : Int) ^ 29 * (2 : Int) ^ 29 = (2 : Int) ^ 58 := by decide
  constructor
  · have hlo : -((2 : Int) ^ 29) * (2 : Int) ^ 29 <= a * b := by
      by_cases h1 : a >= 0
      · by_cases h2 : b >= 0
        · have : 0 <= a * b := Int.mul_nonneg h1 h2
          omega
        · have hmb : -b <= (2 : Int) ^ 29 := by omega
          have hm : a * (-b) <= (2 : Int) ^ 29 * (2 : Int) ^ 29 :=
            Int.mul_le_mul ha.2 hmb (by omega) (by decide)
          have hneg : a * (-b) = -(a * b) := Int.mul_neg a b
          omega
      · by_cases h2 : b >= 0
        · have hma : -a <= (2 : Int) ^ 29 := by omega
          have hm : (-a) * b <= (2 : Int) ^ 29 * (2 : Int) ^ 29 :=
            Int.mul_le_mul hma hb.2 h2 (by decide)
          have hneg : (-a) * b = -(a * b) := Int.neg_mul a b
          omega
        · have : 0 <= a * b := Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
          omega
    omega
  · by_cases h1 : a >= 0
    · by_cases h2 : b >= 0
      · have hm : a * b <= (2 : Int) ^ 29 * (2 : Int) ^ 29 :=
          Int.mul_le_mul ha.2 hb.2 h2 (by decide)
        omega
      · have : a * b <= 0 := Int.mul_nonpos_of_nonneg_of_nonpos h1 (by omega)
        omega
    · by_cases h2 : b >= 0
      · have : a * b <= 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) h2
        omega
      · have hma : -a <= (2 : Int) ^ 29 := by omega
        have hmb : -b <= (2 : Int) ^ 29 := by omega
        have hm : (-a) * (-b) <= (2 : Int) ^ 29 * (2 : Int) ^ 29 :=
          Int.mul_le_mul hma hmb (by omega) (by decide)
        have hpos : (-a) * (-b) = a * b := by
          rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
        omega

theorem sparse_waveguide_stage_respects_holographic_bound (L : Nat) :
    26 * ((L / 3) * (L / 3)) <= 6 * L * L := by
  have hd3 : 3 * (L / 3) <= L := Nat.mul_div_le L 3
  have hsq : 9 * ((L / 3) * (L / 3)) <= L * L := by
    have hm : (3 * (L / 3)) * (3 * (L / 3)) <= L * L := Nat.mul_le_mul hd3 hd3
    have hr : (3 * (L / 3)) * (3 * (L / 3)) = 9 * ((L / 3) * (L / 3)) := by
      rw [Nat.mul_assoc, Nat.mul_left_comm (L / 3) 3 (L / 3), ← Nat.mul_assoc 3 3]
    omega
  rw [Nat.mul_assoc 6 L L]
  omega

end UnifiedWaveguidePercolation
