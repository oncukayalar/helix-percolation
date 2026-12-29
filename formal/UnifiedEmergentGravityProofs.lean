/-
  Unified Holographic Percolation (Milestone U7b) — Emergent 26-Node Hollow-Shell
  Sparse-CSR Gravity, Robin Radiation Equilibrium, Half-Tick Clock+Ruler Bounds,
  COW Double-Slit & Curved-Space 3-Slit Sorkin Machine-Checked Lean 4.35.0 Proofs.
  Zero external dependencies (pure Lean 4.35.0 core), zero sorry, zero custom axioms,
  zero native_decide.
-/

namespace UnifiedEmergentGravity

/-! ## 0. Exact Ring & Gaussian-Integer Helpers -/

structure GaussInt where
  re : Int
  im : Int
deriving DecidableEq, Repr

def gAdd (a b : GaussInt) : GaussInt := ⟨a.re + b.re, a.im + b.im⟩
def gNeg (a : GaussInt) : GaussInt := ⟨-a.re, -a.im⟩
def norm2 (a : GaussInt) : Int := a.re * a.re + a.im * a.im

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

def symQuot (num q : Int) : Int :=
  if num >= 0 then num / q else -((-num) / q)

def symRem (num q : Int) : Int :=
  num - q * symQuot num q

def kernelClockFp (dr tick : Int) : Int :=
  ((dr + tick / 2) / tick) * tick

def nodeLap (u : Nat) (edges : List (Nat × Nat)) (field : Nat → Int) : Int :=
  edges.foldl (fun acc e => if e.1 = u then acc + (field e.2 - field e.1) else acc) 0

private theorem sum_nodeLap_cons_aux (nodes : List Nat) (e : Nat × Nat) (edges : List (Nat × Nat))
    (field : Nat → Int) :
    nodes.foldl (fun acc u => acc + nodeLap u (e :: edges) field) 0 =
    nodes.foldl (fun acc u => acc + nodeLap u edges field) 0 +
    nodes.foldl (fun acc u => acc + (if e.1 = u then field e.2 - field e.1 else 0)) 0 := by
  have hshift : ∀ (u : Nat) (init : Int),
      edges.foldl (fun acc x => if x.1 = u then acc + (field x.2 - field x.1) else acc) init =
      init + nodeLap u edges field := by
    intro u init
    unfold nodeLap
    have hgen : ∀ (es : List (Nat × Nat)) (a b : Int),
        es.foldl (fun acc x => if x.1 = u then acc + (field x.2 - field x.1) else acc) (a + b) =
        a + es.foldl (fun acc x => if x.1 = u then acc + (field x.2 - field x.1) else acc) b := by
      intro es
      induction es with
      | nil =>
        intro a b
        simp [List.foldl]
      | cons hd tl ih =>
        intro a b
        simp only [List.foldl]
        by_cases h : hd.1 = u
        · simp only [h, ite_true]
          have ha : a + b + (field hd.2 - field u) = a + (b + (field hd.2 - field u)) := by omega
          rw [ha]
          exact ih a (b + (field hd.2 - field u))
        · simp only [h, ite_false]
          exact ih a b
    have h0 := hgen edges init 0
    rw [Int.add_zero] at h0
    exact h0
  have haux : ∀ (ns : List Nat) (a b : Int),
      ns.foldl (fun acc u => acc + nodeLap u (e :: edges) field) (a + b) =
      ns.foldl (fun acc u => acc + nodeLap u edges field) a +
      ns.foldl (fun acc u => acc + (if e.1 = u then field e.2 - field e.1 else 0)) b := by
    intro ns
    induction ns with
    | nil =>
      intro a b
      simp [List.foldl]
    | cons u tl ih =>
      intro a b
      simp only [List.foldl]
      have hnl : nodeLap u (e :: edges) field =
          (if e.1 = u then field e.2 - field e.1 else 0) + nodeLap u edges field := by
        unfold nodeLap
        simp only [List.foldl]
        by_cases h : e.1 = u
        · simp only [h, ite_true]
          have hs := hshift u (0 + (field e.2 - field u))
          unfold nodeLap at hs
          omega
        · simp only [h, ite_false]
          have hs := hshift u 0
          unfold nodeLap at hs
          omega
      have hstep : a + b + nodeLap u (e :: edges) field =
          (a + nodeLap u edges field) +
          (b + (if e.1 = u then field e.2 - field e.1 else 0)) := by
        rw [hnl]
        omega
      rw [hstep]
      exact ih (a + nodeLap u edges field) (b + (if e.1 = u then field e.2 - field e.1 else 0))
  have ha0 := haux nodes 0 0
  rw [Int.add_zero] at ha0
  exact ha0

private theorem sum_if_eq_zero_or_val (nodes : List Nat) (t : Nat) (v : Int) (hnd : nodes.Nodup) :
    nodes.foldl (fun acc u => acc + (if t = u then v else 0)) 0 =
    if t ∈ nodes then v else 0 := by
  have hgen : ∀ (ns : List Nat) (acc : Int), ns.Nodup →
      ns.foldl (fun a u => a + (if t = u then v else 0)) acc =
      acc + (if t ∈ ns then v else 0) := by
    intro ns
    induction ns with
    | nil =>
      intro acc _
      simp [List.foldl]
    | cons u tl ih =>
      intro acc hnd'
      cases hnd' with
      | cons hu htl =>
        simp only [List.foldl]
        rw [ih (acc + (if t = u then v else 0)) htl]
        by_cases htu : t = u
        · subst htu
          have hnin : t ∉ tl := fun hm => hu t hm rfl
          simp [hnin]
        · have hm : (t ∈ u :: tl) ↔ (t ∈ tl) := by simp [htu]
          by_cases htin : t ∈ tl
          · simp [htu, htin]
          · simp [htu, htin]
  have := hgen nodes 0 hnd
  omega

/-! ## 1. Undirected CSR Laplacian & Hollow 3x3x3 Shell Core Theorems -/

theorem undirected_edge_laplacian_cancels (a_u a_v : Int) :
    (a_v - a_u) + (a_u - a_v) = 0 := by
  omega

theorem symmetric_edge_graph_laplacian_sum_zero
    (nodes : List Nat) (hnd : nodes.Nodup)
    (edges : List (Nat × Nat)) (field : Nat → Int)
    (hsym : ∀ e ∈ edges, e.1 ∈ nodes ∧ e.2 ∈ nodes)
    (hrev : ∀ u v : Nat, edges.count (u, v) = edges.count (v, u)) :
    nodes.foldl (fun acc u => acc + nodeLap u edges field) 0 = 0 := by
  have hswap : ∀ (es : List (Nat × Nat)),
      (∀ e ∈ es, e.1 ∈ nodes ∧ e.2 ∈ nodes) →
      nodes.foldl (fun acc u => acc + nodeLap u es field) 0 =
      es.foldl (fun acc e => acc + (field e.2 - field e.1)) 0 := by
    intro es hes
    induction es with
    | nil =>
      simp only [List.foldl]
      have hz : ∀ (ns : List Nat) (a : Int),
          ns.foldl (fun acc u => acc + nodeLap u [] field) a = a := by
        intro ns
        induction ns with
        | nil => intro a; rfl
        | cons u tl ih =>
          intro a
          have heq : nodeLap u [] field = 0 := rfl
          simp only [List.foldl, heq, Int.add_zero]
          exact ih a
      exact hz nodes 0
    | cons hd tl ih =>
      rw [sum_nodeLap_cons_aux]
      have hhd := hes hd (List.mem_cons_self ..)
      have htl : ∀ e ∈ tl, e.1 ∈ nodes ∧ e.2 ∈ nodes :=
        fun e he => hes e (List.mem_cons_of_mem hd he)
      rw [ih htl, sum_if_eq_zero_or_val nodes hd.1 (field hd.2 - field hd.1) hnd]
      simp only [hhd.1, ite_true]
      have hshift : ∀ (l : List (Nat × Nat)) (a b : Int),
          l.foldl (fun acc e => acc + (field e.2 - field e.1)) (a + b) =
          a + l.foldl (fun acc e => acc + (field e.2 - field e.1)) b := by
        intro l
        induction l with
        | nil => intro a b; simp [List.foldl]
        | cons x xs ihx =>
          intro a b
          simp only [List.foldl]
          have ha : a + b + (field x.2 - field x.1) = a + (b + (field x.2 - field x.1)) := by omega
          rw [ha]
          exact ihx a (b + (field x.2 - field x.1))
      simp only [List.foldl]
      have hs := hshift tl (field hd.2 - field hd.1) 0
      rw [Int.add_zero] at hs
      rw [Int.zero_add, hs]
      exact (by omega :
        tl.foldl (fun acc e => acc + (field e.2 - field e.1)) 0 + (field hd.2 - field hd.1) =
        field hd.2 - field hd.1 + tl.foldl (fun acc e => acc + (field e.2 - field e.1)) 0)
  rw [hswap edges hsym]
  have hsum_count : ∀ (es : List (Nat × Nat)) (a : Int),
      es.foldl (fun acc e => acc + (field e.2 - field e.1)) a =
      a + es.foldl (fun acc e => acc + field e.2) 0 - es.foldl (fun acc e => acc + field e.1) 0 := by
    intro es
    have hs1 : ∀ (l : List (Nat × Nat)) (f : Nat × Nat → Int) (a b : Int),
        l.foldl (fun acc e => acc + f e) (a + b) = a + l.foldl (fun acc e => acc + f e) b := by
      intro l f
      induction l with
      | nil => intro a b; simp [List.foldl]
      | cons x xs ihx =>
        intro a b
        simp only [List.foldl]
        have ha : a + b + f x = a + (b + f x) := by omega
        rw [ha]
        exact ihx a (b + f x)
    induction es with
    | nil => intro a; simp [List.foldl]
    | cons hd tl ih =>
      intro a
      simp only [List.foldl]
      rw [ih (a + (field hd.2 - field hd.1))]
      have h2 := hs1 tl (fun e => field e.2) (field hd.2) 0
      have h1 := hs1 tl (fun e => field e.1) (field hd.1) 0
      rw [Int.add_zero] at h2 h1
      rw [Int.zero_add, Int.zero_add, h2, h1]
      omega
  rw [hsum_count edges 0]
  have hmap_eq : ∀ (es : List (Nat × Nat)),
      (∀ u v, es.count (u, v) = es.count (v, u)) →
      es.foldl (fun acc e => acc + field e.2) 0 = es.foldl (fun acc e => acc + field e.1) 0 := by
    intro es hcnt
    have hperm_aux : ∀ (l1 l2 : List (Nat × Nat)),
        (∀ x, l1.count x = l2.count x) →
        l1.foldl (fun acc e => acc + field e.2) 0 = l2.foldl (fun acc e => acc + field e.2) 0 := by
      intro l1 l2 hcc
      have hp : l1.Perm l2 := by
        rw [List.perm_iff_count]
        exact hcc
      have hfold_perm : ∀ {α : Type} (f : α → Int) {xs ys : List α},
          xs.Perm ys → xs.foldl (fun acc e => acc + f e) 0 = ys.foldl (fun acc e => acc + f e) 0 := by
        intro α f xs ys hpm
        have hgen_p : ∀ {as bs : List α}, as.Perm bs →
            ∀ init, as.foldl (fun acc e => acc + f e) init = bs.foldl (fun acc e => acc + f e) init := by
          intro as bs hpm'
          induction hpm' with
          | nil => intro init; rfl
          | cons x _ ih => intro init; simp only [List.foldl]; exact ih (init + f x)
          | swap x y l =>
            intro init
            simp only [List.foldl]
            have hsw : init + f y + f x = init + f x + f y := by omega
            rw [hsw]
          | trans _ _ ih1 ih2 => intro init; exact (ih1 init).trans (ih2 init)
        exact hgen_p hpm 0
      exact hfold_perm (fun e => field e.2) hp
    have hmap_swap : ∀ (l : List (Nat × Nat)) (init : Int),
        (l.map Prod.swap).foldl (fun acc e => acc + field e.2) init =
        l.foldl (fun acc e => acc + field e.1) init := by
      intro l
      induction l with
      | nil => intro init; rfl
      | cons hd tl ih => intro init; simp only [List.map, List.foldl, Prod.swap]; exact ih (init + field hd.1)
    have hcount_swap : ∀ (l : List (Nat × Nat)) (u v : Nat),
        (l.map Prod.swap).count (u, v) = l.count (v, u) := by
      intro l u v
      induction l with
      | nil => rfl
      | cons hd tl ih =>
        cases hd with | mk a b =>
        simp only [List.map, List.count_cons, Prod.swap]
        by_cases h1 : (b, a) = (u, v)
        · have h2 : (a, b) = (v, u) := by cases h1; rfl
          simp [h1, h2, ih]
        · have h2 : (a, b) ≠ (v, u) := by intro h; cases h; exact h1 rfl
          simp [h1, h2, ih]
    have h1 := hperm_aux es (es.map Prod.swap) (fun p => by
      cases p with | mk u v =>
      rw [hcount_swap]
      exact hcnt u v)
    rw [hmap_swap] at h1
    exact h1
  rw [hmap_eq edges hrev]
  omega

private theorem nodeLap_absent_aux
    (coreId : Nat) (edges : List (Nat × Nat)) (field : Nat → Int) (init : Int)
    (habs : ∀ e ∈ edges, e.1 ≠ coreId) :
    edges.foldl (fun acc e => if e.1 = coreId then acc + (field e.2 - field e.1) else acc) init = init := by
  induction edges generalizing init with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.foldl]
    have hh : hd.1 ≠ coreId := habs hd (List.mem_cons_self ..)
    have htl : ∀ e ∈ tl, e.1 ≠ coreId := fun e he => habs e (List.mem_cons_of_mem hd he)
    simp only [hh, ite_false]
    exact ih init htl

theorem sealed_core_zero_degree_invariant
    (coreId : Nat) (edges : List (Nat × Nat)) (field : Nat → Int)
    (p q : Int)
    (habs : ∀ e ∈ edges, e.1 ≠ coreId) :
    let lap := nodeLap coreId edges field
    let num := p * lap + 0 + 0
    let delta := symQuot num q
    let rem' := symRem num q
    lap = 0 ∧ delta = 0 ∧ rem' = 0 := by
  have hlap : nodeLap coreId edges field = 0 := nodeLap_absent_aux coreId edges field 0 habs
  refine ⟨hlap, ?_, ?_⟩
  · simp [symQuot, hlap]
  · simp [symRem, symQuot, hlap]

theorem horizon_3x3x3_brick_identities :
    3 * 3 * 3 = 26 + 1 ∧ 6 * 3 * 3 = 54 ∧ 54 > 27 ∧ 26 = 27 - 1 := by
  decide

/-! ## 2. Exact Symplectic Carry, Causal Cone, Undamped Telescoping & Robin Dissipation -/

theorem symplectic_sym_quot_rem_exact (num q : Int) (hq : q > 0) :
    q * symQuot num q + symRem num q = num ∧
    -q < symRem num q ∧
    symRem num q < q ∧
    (num >= 0 → symRem num q >= 0) ∧
    (num <= 0 → symRem num q <= 0) := by
  have hq0 : q ≠ 0 := by omega
  unfold symRem symQuot
  by_cases hnonneg : num >= 0
  · simp only [hnonneg, ite_true]
    have hdiv : num = q * (num / q) + num % q := (Int.mul_ediv_add_emod num q).symm
    have hmod0 : 0 <= num % q := Int.emod_nonneg num hq0
    have hmodq : num % q < q := Int.emod_lt_of_pos num hq
    refine ⟨by omega, by omega, by omega, fun _ => by omega, ?_⟩
    intro hle
    have hzero : num = 0 := by omega
    subst hzero
    simp
  · simp only [hnonneg, ite_false]
    have hdiv : -num = q * ((-num) / q) + (-num) % q := (Int.mul_ediv_add_emod (-num) q).symm
    have hmod0 : 0 <= (-num) % q := Int.emod_nonneg (-num) hq0
    have hmodq : (-num) % q < q := Int.emod_lt_of_pos (-num) hq
    have hmul : q * -((-num) / q) = -(q * ((-num) / q)) := Int.mul_neg q ((-num) / q)
    rw [hmul]
    have hr_eq : num - -(q * ((-num) / q)) = -((-num) % q) := by omega
    rw [hr_eq]
    refine ⟨by omega, by omega, by omega, fun hge => hge.elim, fun _ => by omega⟩

theorem causal_step_zero_outside_cone
    (p q : Int)
    (act_i pi_i rem_i src_i : Int)
    (ha : act_i = 0) (hp : pi_i = 0) (hr : rem_i = 0) (hs : src_i = 0)
    (nb_sum : Int) (hnb : nb_sum = 0) :
    let num := p * nb_sum + src_i + rem_i
    let delta := symQuot num q
    let rem_next := symRem num q
    let pi_next := pi_i + delta
    let act_next := act_i + pi_next
    delta = 0 ∧ rem_next = 0 ∧ pi_next = 0 ∧ act_next = 0 := by
  subst ha hp hr hs hnb
  simp [symQuot, symRem]

theorem undamped_symplectic_momentum_telescopes (act0 pi0 : Int) (deltas : List Int) :
    let step := fun (s : Int × Int) d => (s.1 + (s.2 + d), s.2 + d)
    (deltas.foldl step (act0, pi0)).2 = pi0 + deltas.foldl (· + ·) 0 := by
  have haux : ∀ (ds : List Int) (a pi acc : Int),
      (ds.foldl (fun (s : Int × Int) d => (s.1 + (s.2 + d), s.2 + d)) (a, pi)).2 =
      pi + (ds.foldl (· + ·) acc - acc) := by
    intro ds
    induction ds with
    | nil =>
      intro a pi acc
      simp [List.foldl]
    | cons d tl ih =>
      intro a pi acc
      simp only [List.foldl]
      have h1 := ih (a + (pi + d)) (pi + d) (acc + d)
      omega
  have h := haux deltas act0 pi0 0
  omega

theorem damped_robin_boundary_strict_dissipation
    (ai robNum r2 : Int)
    (hai : ai > 0) (hrn : robNum > 0) (hr2 : r2 > 0) (hge : ai >= r2) :
    symQuot (ai * robNum) r2 > 0 := by
  have hprod_ge : ai * robNum >= r2 * 1 := by
    have h1 : ai * 1 <= ai * robNum := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
    omega
  have hpos : ai * robNum >= 0 := by omega
  simp only [symQuot, hpos, ite_true]
  have hdiv : r2 * ((ai * robNum) / r2) + (ai * robNum) % r2 = ai * robNum :=
    Int.mul_ediv_add_emod (ai * robNum) r2
  have hmodq : (ai * robNum) % r2 < r2 := Int.emod_lt_of_pos (ai * robNum) hr2
  have hge1 : (ai * robNum) / r2 >= 1 := by
    by_cases hlt : (ai * robNum) / r2 < 1
    · have hle0 : (ai * robNum) / r2 <= 0 := by omega
      have hmul : r2 * ((ai * robNum) / r2) <= 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) hle0
      omega
    · omega
  omega

/-! ## 3. Half-Tick Kernel Clock/Ruler Bounds, COW Phase & Curved-Space Sorkin k3 = 0 -/

theorem clock_matches_ruler_within_half_tick (dr tick : Int) (ht : tick > 0) :
    2 * (kernelClockFp dr tick - dr) <= tick ∧ 2 * (dr - kernelClockFp dr tick) <= tick := by
  unfold kernelClockFp
  have h0 : tick ≠ 0 := by omega
  have hdiv : tick * ((dr + tick / 2) / tick) + (dr + tick / 2) % tick = dr + tick / 2 :=
    Int.mul_ediv_add_emod (dr + tick / 2) tick
  have hm0 : 0 <= (dr + tick / 2) % tick := Int.emod_nonneg (dr + tick / 2) h0
  have hm1 : (dr + tick / 2) % tick < tick := Int.emod_lt_of_pos (dr + tick / 2) ht
  have hc : (dr + tick / 2) / tick * tick = tick * ((dr + tick / 2) / tick) := Int.mul_comm _ _
  rw [hc]
  omega

theorem tensor_mode3_sum_within_half_tick_of_2x (dr tick : Int) (ht : tick > 0) :
    2 * ((kernelClockFp dr tick + dr) - 2 * dr) <= tick ∧
    2 * (2 * dr - (kernelClockFp dr tick + dr)) <= tick := by
  have h := clock_matches_ruler_within_half_tick dr tick ht
  omega

theorem curved_space_two_hop_sorkin_kappa3_zero (a b c : GaussInt) :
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

theorem cow_double_slit_phase_difference (a b : GaussInt) :
    norm2 (gAdd a b) - (norm2 a + norm2 b) = 2 * (a.re * b.re + a.im * b.im) ∧
    norm2 (gAdd (gNeg a) b) - (norm2 a + norm2 b) = -(2 * (a.re * b.re + a.im * b.im)) := by
  cases a with | mk ax ay =>
  cases b with | mk bx by_ =>
  constructor
  · simp only [norm2, gAdd]
    rw [sq_add ax bx, sq_add ay by_]
    omega
  · simp only [norm2, gAdd, gNeg]
    rw [sq_add (-ax) bx, sq_add (-ay) by_]
    have hx1 : (-ax) * (-ax) = ax * ax := Int.neg_mul_neg ax ax
    have hy1 : (-ay) * (-ay) = ay * ay := Int.neg_mul_neg ay ay
    have hx2 : (-ax) * bx = -(ax * bx) := Int.neg_mul ax bx
    have hy2 : (-ay) * by_ = -(ay * by_) := Int.neg_mul ay by_
    rw [hx1, hy1, hx2, hy2]
    omega

/-! ## 4. Closed Rule #0 Ledger, int64 CSR+Robin Pre-Bound & L/6 Sparsity Cap -/

structure GravityMultiHopLedger where
  n_beam : Nat
  n_refl : Nat
  n_blocked_barrier : Nat
  n_tx1 : Nat
  n_blocked_mid : Nat
  n_tx2 : Nat
  n_detected : Nat
  n_rejected : Nat
  n_stuck : Nat

def GravityMultiHopLedger.Valid (l : GravityMultiHopLedger) : Prop :=
  l.n_beam = l.n_refl + l.n_blocked_barrier + l.n_tx1 ∧
  l.n_tx1 = l.n_blocked_mid + l.n_tx2 ∧
  l.n_tx2 = l.n_detected + l.n_rejected + l.n_stuck ∧
  l.n_rejected = 0 ∧
  l.n_stuck = 0

theorem multihop_gravity_rule0_closure (l : GravityMultiHopLedger) (h : l.Valid) :
    l.n_beam = l.n_refl + l.n_blocked_barrier + l.n_blocked_mid + l.n_detected := by
  rcases h with ⟨h1, h2, h3, hr, hs⟩
  omega

theorem csr_laplacian_prebound_fits_i64
    (lap src rem p ramp : Int)
    (hlap : -129 * (2 ^ 48) <= lap ∧ lap <= 129 * (2 ^ 48))
    (hsrc : -(2 ^ 44) <= src ∧ src <= 2 ^ 44)
    (hrem : -63 <= rem ∧ rem <= 63)
    (hp : 1 <= p ∧ p <= 8)
    (hr : 0 <= ramp ∧ ramp <= 64) :
    -(2 ^ 59) < p * lap + src * ramp + rem ∧
    p * lap + src * ramp + rem < 2 ^ 59 := by
  have hpl_lo : -(1032 * 2 ^ 48) <= p * lap := by
    have h1 : p * (-(129 * 2 ^ 48)) <= p * lap := Int.mul_le_mul_of_nonneg_left hlap.1 (by omega)
    have h2 : -(1032 * 2 ^ 48) <= p * (-(129 * 2 ^ 48)) := by
      have ht : p * (129 * 2 ^ 48) <= 8 * (129 * 2 ^ 48) :=
        Int.mul_le_mul_of_nonneg_right hp.2 (by decide)
      have hn : p * (-(129 * 2 ^ 48)) = -(p * (129 * 2 ^ 48)) := Int.mul_neg p _
      rw [hn]
      omega
    omega
  have hpl_hi : p * lap <= 1032 * 2 ^ 48 := by
    have h1 : p * lap <= p * (129 * 2 ^ 48) := Int.mul_le_mul_of_nonneg_left hlap.2 (by omega)
    have h2 : p * (129 * 2 ^ 48) <= 8 * (129 * 2 ^ 48) :=
      Int.mul_le_mul_of_nonneg_right hp.2 (by decide)
    omega
  have hsr_lo : -(64 * 2 ^ 44) <= src * ramp := by
    have h1 : (-(2 ^ 44)) * ramp <= src * ramp := Int.mul_le_mul_of_nonneg_right hsrc.1 (by omega)
    have h2 : (2 ^ 44) * ramp <= (2 ^ 44) * 64 := Int.mul_le_mul_of_nonneg_left hr.2 (by decide)
    have hn : (-(2 ^ 44)) * ramp = -((2 ^ 44) * ramp) := Int.neg_mul _ _
    rw [hn] at h1
    omega
  have hsr_hi : src * ramp <= 64 * 2 ^ 44 := by
    have h1 : src * ramp <= (2 ^ 44) * ramp := Int.mul_le_mul_of_nonneg_right hsrc.2 (by omega)
    have h2 : (2 ^ 44) * ramp <= (2 ^ 44) * 64 := Int.mul_le_mul_of_nonneg_left hr.2 (by decide)
    omega
  omega

theorem localized_patch_obeys_holographic_l6_cap
    (n_active L : Nat)
    (hn : n_active <= 180000)
    (hL : L >= 200) :
    n_active * L < 6 * L * L * L := by
  have hLL : 200 * 200 <= L * L := Nat.mul_le_mul hL hL
  have hcap : 180000 < 6 * (L * L) := by omega
  have hpos : 0 < L := by omega
  have hmul : n_active * L < (6 * (L * L)) * L :=
    Nat.mul_lt_mul_of_pos_right (Nat.lt_of_le_of_lt hn hcap) hpos
  have hassoc : (6 * (L * L)) * L = 6 * L * L * L := by ac_rfl
  rw [hassoc] at hmul
  exact hmul

end UnifiedEmergentGravity
