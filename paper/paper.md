---
title: "An order-24 matrix exponential kernel from five matrix products, and dimension-optimal schemes for five and six products"
author: "Frostbyrne — github.com/Frostbyrne/matrix-exp-schemes"
date: "December 2026 (technical report, v1.4)"
---

## Abstract

Scaling-and-squaring algorithms for the matrix exponential spend most of their time on matrix–matrix products. They evaluate a polynomial approximant P(A) ≈ e^A and then square it repeatedly. We search the *general* computational graph with m products: each product multiplies two arbitrary linear combinations of all previous nodes. Only the leading Taylor coefficients of exp are imposed. We report three results. **(i)** A real scheme with **5 products** whose degree-32 polynomial agrees with the Taylor series of exp **through x²⁴** (a "24+" approximant). The best previously published 5-product approximant is 21+. **(ii)** A real scheme with **6 products** agreeing **through x³⁵**. In both cases the number of matched coefficients equals m², the proven dimension of the set of polynomials computable with m products, so both are dimension-optimal. **(iii)** A 6-product matrix cosine of order 43+; the previous best is 34+. Existence of exact real solutions is proved by interval Krawczyk tests. The published 60–80-digit coefficients are checked independently in exact rational arithmetic. Within the solution fibre we minimise a rounding-error majorant and then sparsify, leaving 33 nonzero coefficients. The resulting 24+ kernel has backward-error threshold θ = 2.5535 in double precision; the T18 kernel used by PyTorch has 1.0909. On a 60-matrix benchmark it uses 11.8% fewer products than T18 with 3.6× lower median error (4.2u vs 15.2u), and it is also more accurate than SciPy's Padé-13 (5.4u). A cost argument shows that m = 5 is the cost-optimal kernel size for scaling and squaring in both double and single precision.

## 1. Problem and model

Let a scheme with m products be defined by

    B₀ = I,  B₁ = A,  B₂ = A·A,
    B_{k+1} = (Σ_{j≤k} a_{kj} B_j)(Σ_{j≤k} b_{kj} B_j),   k = 2,…,m,
    P(A) = Σ_{j≤m+1} c_j B_j.

P is a polynomial of degree ≤ 2^m, and scalar operations are free. This is the DegOpt / computational-graph form of Jarlebring, Fasi and Ringh, and it contains the families of Paterson–Stockmeyer, Sastre and Bader–Blanes–Casas. Jarlebring & Lorentzon (arXiv:2504.01500) proved that the set of polynomials computable with m products has dimension m². Hence for a generic target at most m² leading coefficients can be imposed, i.e. order (m² − 1)+.

**Prior art.** These are the best approximants of exp with 5 and 6 products that we found, checked in primary sources:

- T18 and T22 (Bader, Blanes & Casas 2019; used by `torch.linalg.matrix_exp`).
- 21+ and T24 (Sastre, Ibáñez & Defez 2019). Sastre & Ibáñez (*Mathematics* 9:1600, 2021) state: "with cost 4M and 5M, one can get an order of approximation 15+ and 21+, respectively".
- T20 (real) and T30 real / T32 complex (Jarlebring & Lorentzon 2025, numerical).
- A degree-20 general polynomial with 5 products (Sastre et al., *WSEAS Trans. Math.* 24, 2025).

For the cosine with 6 products, 34+ is reported (Sastre & Ibáñez 2021).

## 2. Search

1. **Plus-mode least squares.** We minimise Σ_{k≤d} ((p_k − t_k)/t_k)², where t_k = s^k/k! for a scaled variable x = s·y, using Levenberg–Marquardt with an analytic forward-mode Jacobian. Coefficients above degree d are left free. For m = 5, d = 24 this converges from most random starts within seconds.
2. **Degree continuation.** For m = 6 we solve for d₀ and then raise d one step at a time from the previous solution, on GitHub Actions runners. This reached d = 35.
3. **Fibre optimisation.** The solutions of the d + 1 equations in 43 unknowns (m = 5) form 18-dimensional fibres, all giving the same polynomial. We descend a rounding-error majorant along the fibre: an evaluation of the scheme with absolute values that accumulates one unit of roundoff per node. We use projected gradient steps followed by a Gauss–Newton retraction. This reduces the majorant from 156 to 18.
4. **Sparsification.** We greedily force single coefficients to exactly zero by homotopy inside the fibre, keeping the choice that most lowers the majorant. Ten coefficients can be zeroed, and the majorant falls to 11.7; T18 scores 20.5 at the same norm.

## 3. Certification

For each scheme we refine all parameters by Newton's method to 60–80 digits. We then select d + 1 free parameters by column-pivoted QR, fix the others (including the forced zeros) at exactly representable values, and run an interval Krawczyk test with mpmath interval arithmetic and a forward-mode interval Jacobian over a box of radius 10⁻³⁰–10⁻⁴⁰. The test succeeds for every reported scheme. It proves that an exact real parameter vector exists in the box, so the polynomial matches the Taylor coefficients exactly. Independently, `verify.py` (pure Python, `fractions`) expands the published decimal coefficients and reports max_{k≤d} |p_k/c_k − 1|:

| scheme | products | matched | check | next relative coefficient errors |
|---|---|---|---|---|
| exp 24+ (sparse, recommended) | 5 | x⁰…x²⁴ | 1.1·10⁻⁵⁹ | +0.029, +0.074, +0.074 |
| exp 35+ | 6 | x⁰…x³⁵ | 4.9·10⁻⁷⁷ | −117, −426, −1695 |
| exp 40+ | 7 | x⁰…x⁴⁰ | 2.3·10⁻⁶⁴ | ≈ −1.4·10⁵ |
| cos 43+ (polynomial in A²) | 6 | A⁰…A⁴³ | 6.1·10⁻⁷⁶ | ≈ −1.6·10⁵ |

## 4. Floating-point behaviour

**Backward error.** Following Al-Mohy & Higham, θ is the largest x with Σ_k |h_k| x^k ≤ u·x, where h(x) = log(e^{−x} P(x)). Our code reproduces PyTorch's θ₁₈ = 1.090863719… exactly. For the 24+ kernel θ = 2.5535 (u = 2⁻⁵³) and 5.3225 (u = 2⁻²⁴); for T18 the values are 1.0909 and 3.0101. For the 6-product 35+ kernel θ = 4.2132.

**Accuracy and cost.** The benchmark uses 60 matrices of order 10 (dense Gaussian, non-normal triangular, shifted) with 1-norms log-uniform in [0.5, 500]; the reference is mpmath `expm` at 50 digits.

| method | mean products | median error / u |
|---|---|---|
| PyTorch T18 + squaring | 9.43 | 15.2 |
| SciPy Padé-13 (solve = 4/3 product) | 9.90 | 5.4 |
| **24+ (sparse) + squaring** | **8.32** | **4.2** |

**Timing.** Both kernels are implemented in identical NumPy code: in-place axpy linear combinations, identity terms added on the diagonal, and their own θ for scaling and squaring (`fair_bench.py`). We time 12 matrices per size with 1-norms log-uniform in [2, 100] on a GitHub Actions runner (AMD EPYC 9V74, 4 vCPU, OpenBLAS), taking the minimum of 3 runs. Single-threaded, the speedups of 24+ over T18 are 0.93 (n = 64), 1.06 (128), 1.14 (256), **1.17 (512)** and 1.14 (1024). Multi-threaded, they are 1.07, 1.10, 1.08 and 1.08 for n = 256, 512, 1024 and 2048. At n = 64 the extra linear combinations outweigh the saved product. Raw output: `results/fair_1thread.txt`, `results/fair_mthread.txt`.

## 5. How many products should a kernel use?

For a large norm, scaling and squaring with an m-product kernel costs about m − log₂θ + log₂‖A‖. The kernel-dependent term m − log₂θ is 4.87 for T18, 4.91 for Padé-13, 4.56 for 15+, 4.18 for exact T30 (6 products) and **3.65 for 24+**. The certified 35+ (6 products) gives 3.93. Ideal dimension-optimal kernels with 7 and 8 products would give ≈ 4.00 and ≈ 4.41. Since at most about m² coefficients can be matched, **m = 5 is the cost-optimal kernel size**. The same ordering holds for u = 2⁻²⁴.

## 6. Limitations and open questions

- We have not proved that 25+ (5 products) or 36+ (6 products) is impossible. Numerically, 300 random starts for 25+ never converged: the best scaled residual was 5.7·10⁻⁹, against about 10⁻²⁹ for 24+.
- Order (m² − 1)+ is attained for m = 3, 4, 5, 6. For m = 7 we certified a real 40+ scheme; the best published real 7-product scheme is T30, and the complex T42 is due to Jarlebring & Lorentzon. Continuation stalled there, so 48+ (m = 7) and 63+ (m = 8) are open.
- The 35+ and cos 43+ schemes are order records. Their tail coefficients are large, and we have not stability-tuned them.
- θ is a backward-error criterion; actual errors depend on conditioning and on rounding of the coefficients, which is why we report measurements.

## References

Al-Mohy & Higham, SIAM J. Matrix Anal. Appl. 31 (2009). — Bader, Blanes & Casas, *Mathematics* 7 (2019) 1174. — Jarlebring, Fasi & Ringh, arXiv:2107.12198. — Jarlebring & Lorentzon, arXiv:2504.01500. — Paterson & Stockmeyer, SIAM J. Comput. 2 (1973). — Sastre, Ibáñez & Defez, Appl. Math. Comput. 340 (2019). — Sastre & Ibáñez, *Mathematics* 9 (2021) 1600. — Sastre, Ibáñez, Alonso & Defez, *WSEAS Trans. Math.* 24 (2025) 684–693. — Seydaoğlu, Bader, Blanes & Casas, arXiv:2010.00465.
