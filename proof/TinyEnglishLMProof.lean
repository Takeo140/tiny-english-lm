/-! Core proof for tiny-english-lm (Lean 4, core only). Scope: arithmetic core invariants as defined here; training and accuracy are empirical and outside the proof. -/
namespace Proof

def clamp (lo hi x : Int) : Int := if x < lo then lo else if hi < x then hi else x
theorem clamp_le (h : lo ≤ hi) : clamp lo hi x ≤ hi := by unfold clamp; by_cases h1 : x < lo <;> by_cases h2 : hi < x <;> simp [h1, h2] <;> omega
theorem le_clamp (h : lo ≤ hi) : lo ≤ clamp lo hi x := by unfold clamp; by_cases h1 : x < lo <;> by_cases h2 : hi < x <;> simp [h1, h2] <;> omega
theorem clamp_idem (h : lo ≤ hi) : clamp lo hi (clamp lo hi x) = clamp lo hi x := by
  have h1 := le_clamp h (x:=x); have h2 := clamp_le h (x:=x); unfold clamp; rw [if_neg (by omega), if_neg (by omega)]

def argmax2 (a b : Int) : Nat := if b ≤ a then 0 else 1
theorem argmax2_max : (if argmax2 a b = 0 then a else b) ≥ a ∧ (if argmax2 a b = 0 then a else b) ≥ b := by
  unfold argmax2; split <;> omega

theorem token_in_range (n vocab : Nat) (h : n < vocab) : n % vocab < vocab := Nat.mod_lt _ (by omega)

end Proof
