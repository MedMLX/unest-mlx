; Z3 verification of UNesT spatial hierarchy, edge % 6 tiling, decoder skip
; alignment, and 8-block attention chunk coverage.
; Proves the negation of each invariant is unsat.

(set-logic QF_NIA)

(define-fun pool_out ((e Int)) Int (+ (div (- e 1) 2) 1))

; --- 1. 96^3 window encoder/transformer/decoder shape consistency -----------
(push)
(define-fun w () Int 96)
(define-fun e0 () Int (div w 4))
(define-fun e1 () Int (pool_out e0))
(define-fun e2 () Int (pool_out e1))
(define-fun e_enc10 () Int (pool_out e2))

(define-fun d5 () Int (* 2 e_enc10))
(define-fun d4 () Int (* 2 d5))
(define-fun d3 () Int (* 2 d4))
(define-fun d2 () Int (* 2 d3))
(define-fun d1 () Int (* 2 d2))

(assert (not (and
    (= e0 24) (= (mod e0 6) 0) (= (div e0 6) 4)
    (= e1 12) (= (mod e1 6) 0) (= (div e1 6) 2)
    (= e2 6)  (= (mod e2 6) 0) (= (div e2 6) 1)
    (= e_enc10 3)
    (= d5 e2)
    (= d4 e1)
    (= d3 e0)
    (= d2 (* 2 e0))
    (= d1 w)
)))
(check-sat)
(pop)

; --- 2. edge % 6 == 0 exact tiling vs silent truncation ---------------------
(push)
(declare-const edge Int)
(assert (>= edge 1))
(define-fun tiled () Int (* 6 (div edge 6)))

; Negation of: (edge % 6 == 0 => tiled == edge) and (edge % 6 != 0 => tiled < edge).
(assert (not (and
    (=> (= (mod edge 6) 0) (= tiled edge))
    (=> (not (= (mod edge 6) 0)) (< tiled edge))
)))
(check-sat)
(pop)

; --- 3. 8-block chunking covers [0, blocks) exactly -------------------------
(push)
(declare-const blocks Int)
(declare-const i Int)
(assert (>= blocks 1))
(assert (<= 0 i))
(assert (< i blocks))

(define-fun chunk_idx () Int (div i 8))
(define-fun start () Int (* 8 chunk_idx))
(define-fun raw_stop () Int (+ start 8))
(define-fun stop () Int (ite (< raw_stop blocks) raw_stop blocks))

(assert (not (and
    (<= 0 start)
    (<= start i)
    (< i stop)
    (<= stop blocks)
    (<= 1 (- stop start))
    (<= (- stop start) 8)
)))
(check-sat)
(pop)
