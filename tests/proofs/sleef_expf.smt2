; Z3 verification of _sleef_expf range-reduction and exponent bit-packing invariants.
; Proves the negation of each invariant is unsat.

(set-logic ALL)

; --- 1. Integer rounding bound on in_range = [-104, 88.72283] ---------------
(push)
(declare-const x Real)
(declare-const q Int)
(define-fun log2e () Real (/ 14426950408889634 10000000000000000))

(assert (<= (- 104.0) x))
(assert (<= x (/ 8872284 100000)))
(assert (<= (- (/ 1.0 2.0)) (- (* x log2e) (to_real q))))
(assert (<= (- (* x log2e) (to_real q)) (/ 1.0 2.0)))

; Negation of -150 <= q <= 128 must be unsat.
(assert (not (and (<= (- 150) q) (<= q 128))))
(check-sat)
(pop)

; --- 2. IEEE-754 float32 biased exponent safety for bit-packed 2^q ----------
(push)
(declare-const q_bv (_ BitVec 32))
(define-fun bv_min_q () (_ BitVec 32) (bvneg (_ bv150 32)))
(define-fun bv_max_q () (_ BitVec 32) (_ bv128 32))

(assert (bvsle bv_min_q q_bv))
(assert (bvsle q_bv bv_max_q))

(define-fun half () (_ BitVec 32) (bvashr q_bv (_ bv1 32)))
(define-fun rem () (_ BitVec 32) (bvsub q_bv half))
(define-fun exp1 () (_ BitVec 32) (bvadd half (_ bv127 32)))
(define-fun exp2 () (_ BitVec 32) (bvadd rem (_ bv127 32)))
(define-fun bits1 () (_ BitVec 32) (bvshl exp1 (_ bv23 32)))
(define-fun bits2 () (_ BitVec 32) (bvshl exp2 (_ bv23 32)))

; Negation of: both biased exponents lie strictly in [1, 254] (normal float32)
; and both packed words are positive finite powers of two.
(assert (not (and
    (bvsle (_ bv52 32) exp1) (bvsle exp1 (_ bv191 32))
    (bvsle (_ bv52 32) exp2) (bvsle exp2 (_ bv191 32))
    (bvsle (_ bv1 32) exp1) (bvsle exp1 (_ bv254 32))
    (bvsle (_ bv1 32) exp2) (bvsle exp2 (_ bv254 32))
    (bvslt (_ bv0 32) bits1)
    (bvslt (_ bv0 32) bits2)
)))
(check-sat)
(pop)

; --- 3. Disjoint and exhaustive output regime partition --------------------
(push)
(declare-const x_val Real)
(declare-const is_nan Bool)

(define-fun underflow () Bool (and (not is_nan) (< x_val (- 104.0))))
(define-fun overflow () Bool (and (not is_nan) (> x_val (/ 8872283 100000))))
(define-fun in_range () Bool (and (not is_nan) (<= (- 104.0) x_val) (<= x_val (/ 8872283 100000))))

; Negation of (exactly one of {is_nan, underflow, overflow, in_range} holds).
(assert (not (and
    (or is_nan underflow overflow in_range)
    (not (and is_nan underflow))
    (not (and is_nan overflow))
    (not (and is_nan in_range))
    (not (and underflow overflow))
    (not (and underflow in_range))
    (not (and overflow in_range))
)))
(check-sat)
(pop)
