---
title: Matrix exponential with fewer matrix products
---

[![verify](https://github.com/Frostbyrne/matrix-exp-schemes/actions/workflows/verify.yml/badge.svg)](https://github.com/Frostbyrne/matrix-exp-schemes/actions/workflows/verify.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24943348.svg)](https://doi.org/10.5281/zenodo.24943348)

# Matrix exponential with fewer matrix products: a certified order-24 kernel from 5 products

**Headline result.** We give a scheme that evaluates a degree-32 matrix polynomial using **5 matrix–matrix products** and whose first 25 coefficients agree **exactly** with the Taylor series of `exp(x)`. In the usual notation it is a **"24+" approximant from 5 products**. The best previously published 5-product approximant is **21+** (Sastre, Ibáñez & Defez, *Boosting the computation of the matrix exponential*, AMC 2019, also used in arXiv:2404.12789 and arXiv:2512.20777). The schemes in production libraries are lower still: PyTorch's `torch.linalg.matrix_exp` uses T18 (Bader, Blanes & Casas 2019).

Matching 25 coefficients is the most this model can reach. The set of polynomials computable with *m* products has dimension exactly *m*² (Jarlebring & Lorentzon, arXiv:2504.01500), and 25 = 5². The analogous statement holds for 3 products (T8, 9 coefficients) and 4 products (15+, 16 coefficients).

| | PyTorch T18 (5 products) | **this work, 24+ (5 products)** |
|---|---|---|
| order of agreement with exp | 18 | **24** |
| backward-error threshold θ, double (u = 2⁻⁵³) | 1.0909 | **2.5535** |
| backward-error threshold θ, single (u = 2⁻²⁴) | 3.0101 | **5.3225** |
| mean matrix products, scaling & squaring, ‖A‖₁ ∈ [0.5, 500] | 9.43 | **8.32** (−11.8%) |
| median relative error / u (60-matrix benchmark below) | 15.2 | **4.2** |

For a matrix of large norm, the larger θ removes log₂(2.5535/1.0909) ≈ 1.23 squarings, so about **1.2 fewer matrix products per `expm` call** in double precision and about 0.8 fewer in single. The stability-optimized, sparsified coefficients are also *more* accurate: 3.6× lower median error than T18, and lower than SciPy's Padé-13 (5.4u), which costs more products.

## Verify in 5 minutes

You don't need to trust the search code or its author. From a clean clone, two independent checks cover every published scheme:

```sh
git clone https://github.com/Frostbyrne/matrix-exp-schemes && cd matrix-exp-schemes
python3 verify.py cert/m5d24_sparse.json          # exact rational arithmetic, stdlib only, ~1 s
python3 -m venv .v && .v/bin/pip install -r requirements-verify.txt   # pinned mpmath/numpy/scipy
PY=.v/bin/python ./verify_all.sh                   # all 13 certificates, both checks, ~3 min
```

- **`verify.py` (exact).** It reads the published decimal coefficients as exact rationals, expands the scheme symbolically with Python's `fractions`, counts the matrix products, and prints max |p_k/c_k − 1| over the claimed Taylor coefficients. It fails unless the value is below 10⁻⁴⁰; the published values give 10⁻⁵⁴–10⁻⁷⁷.
- **`refine.py` (proof of an exact solution).** It runs an interval Krawczyk test with mpmath interval arithmetic and a forward-mode interval Jacobian, in a box of radius 10⁻³⁰–10⁻⁴⁰ around the published coefficients. Success proves that an *exact* real coefficient vector exists there, so the polynomial matches the Taylor coefficients exactly, not merely to 60 digits. It prints `RESULT: PROVED` and exits non-zero otherwise.
- **CI.** The [verify workflow](.github/workflows/verify.yml) runs both checks on every push (badge above).

## The scheme

Let `Y = A/s` with `s = 8.830022075055188324…`. Then

```
B0 = I,  B1 = Y,  B2 = Y·Y                                     (product 1)
B_{k+1} = (Σ_{j≤k} a_kj B_j) · (Σ_{j≤k} b_kj B_j),   k = 2,3,4,5   (products 2–5)
P(A)    = Σ_{j≤6} c_j B_j
```

The coefficients (a, b, c) are in [`cert/m5d24_sparse.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/m5d24_sparse.json). Of the 43 coefficients, 10 are exactly zero; the dense variant is [`cert/m5d24_best.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/m5d24_best.json), with 60 significant digits (field `params`, in the order a₂,b₂,a₃,b₃,a₄,b₄,a₅,b₅,c). A NumPy implementation with scaling and squaring is [`expm_new.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/expm_new.py). The polynomial P has degree 32. Its coefficients of x²⁵, x²⁶, x²⁷ differ from 1/k! by +2.9%, +7.4% and +7.4%; θ accounts for all of these differences.

## Evidence

1. **Exact-arithmetic check (independent, no dependencies).** `python3 verify.py cert/m5d24_sparse.json cert/m5d24_best.json` converts the published decimals to exact rationals. It expands the scheme symbolically and confirms 5 products and max_{k≤24} |p_k·k! − 1| = 1.3·10⁻⁵⁹.
2. **Existence of an exact solution (rigorous).** `refine.py` refines the coefficients by Newton's method to 60 digits. It then proves with an interval Krawczyk test (mpmath interval arithmetic, forward-mode interval Jacobian) that an *exact* real solution exists within 10⁻³⁰ of the published values, with the other 18 parameters fixed. The polynomial matches T24 exactly, not just to 60 digits. Four distinct 24+ solutions were certified this way.
3. **Backward-error threshold.** `theta.py` computes θ in the Al-Mohy–Higham sense: the largest x with Σ_k |h_k| x^k ≤ u·x, where h(x) = log(e^{−x}P(x)), using 200 terms at 60 digits. The same code reproduces PyTorch's θ18 = 1.090863719… to all printed digits.
4. **Floating-point benchmark.** `bench.py` uses 60 matrices (10×10: dense Gaussian, non-normal upper triangular, shifted) with 1-norms log-uniform in [0.5, 500]. The reference is mpmath `expm` at 50 digits. It compares the new kernel, PyTorch's T18 (coefficients copied from `aten/src/ATen/native/LinearAlgebra.cpp`) and SciPy's Padé-13 `expm`.

## Prior art (checked against primary sources)

| source | best exp approximant with 5 products | with 6 products |
|---|---|---|
| Bader, Blanes & Casas 2019 (used by PyTorch) | T18 | T22 |
| Sastre, Ibáñez & Defez 2019, "Boosting…" | 21+ | T24 |
| Sastre & Ibáñez, *Mathematics* 9 (2021) 1600 ([open copy](https://riunet.upv.es/handle/10251/186801)) | "with cost 4M and 5M, one can get an order of approximation 15+ and 21+, respectively" | (cosine: 34+) |
| Jarlebring & Lorentzon, arXiv:2504.01500 (2025) | T20 (numerical; real) | T30 real / T32 complex |
| Sastre, Ibáñez, Alonso & Defez, *WSEAS Trans. Math.* 24 (2025) 684–693 | "a degree-20 matrix polynomial using only 5 matrix multiplications" | — |
| arXiv:2404.12789, arXiv:2512.20777, arXiv:2603.23143, arXiv:2607.28286 | ≤ 21+ | ≤ 24 |
| **this work** | **24+** (real, certified) | **35+** (real, certified; θ = 4.21); 7 products: real **44+** (certified; θ = 6.69), beyond the complex T42; cosine **43+** (certified; order only); φ₁–φ₃ **24+** with 5 products (vs PS degree 12) |

If you know of an earlier 22+ or higher 5-product scheme, please open an issue and we will correct this page.

## Secondary result: 35+ from 6 products (real coefficients)

[`cert/m6d35.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/m6d35.json) is a real 6-product scheme (degree 64) whose coefficients agree with exp's Taylor series **through x³⁵**. Its 36 matched coefficients equal the dimension m² = 36, so this is again the most the model allows. It was found by degree continuation on GitHub Actions runners and certified the same way: an exact-rational check gives agreement to 4.9·10⁻⁷⁷, and a Krawczyk existence proof covers the exact solution. The best real 6-product results we found in the literature are T30 (Jarlebring & Lorentzon 2025; their T32 needs complex coefficients) and T24 (Sastre et al. 2019). Its x³⁶–x³⁸ coefficients are off by factors of about 10²–10³, so θ = 4.2132. That gives m − log₂θ = 3.93, worse than the 5-product 24+ kernel (3.65), as the next section predicts. An earlier certified 32+ scheme is kept in [`cert/m6d32.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/m6d32.json).

**Pattern.** With m products, the maximum (m² − 1)+ is attained for m = 3 (T8), 4 (15+), 5 (24+, this work) and 6 (35+, this work). For 7 products, warm-starting from the 6-product 35+ scheme (embedding it with a small seventh product, [`embed.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/embed.py)) and continuing upward gave a real **44+** scheme ([`cert/m7d44.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/m7d44.json)). It has exact-rational agreement 2.2·10⁻⁷², is Krawczyk-certified, and has θ = 6.6877. **This exceeds the best published 7-product scheme**, the T42 of Jarlebring & Lorentzon (2025), which needs complex coefficients. The best published real 7-product scheme is T30 (Sastre et al. 2019). Its cost term m − log₂θ = 4.26 is still worse than the 5-product kernel's 3.65. Intermediate certified schemes are kept in [`cert/m7d42.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/m7d42.json) (θ = 6.03) and [`cert/m7d40.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/m7d40.json). Whether 48+ is reachable with 7 products, and 63+ with 8, remains open.

## Secondary result: matrix cosine of order 43+ from 6 products

[`cert/cos_m5d21.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/cos_m5d21.json) evaluates a polynomial in B = A² using 5 more products (6 in total). Its coefficients agree with cos(A) = Σ(−1)^k B^k/(2k)! **through B²¹, i.e. through A⁴³** (the odd terms vanish identically). This is certified: an exact-rational check gives agreement to 6·10⁻⁷⁶, and a Krawczyk existence proof covers the exact solution (`python3 verify.py cert/cos_m5d21.json`). The best previously reported cosine order with 6 products is 34+ (Sastre & Ibáñez 2021, who also cite 30 from earlier work). Like the 6-product exp result, this is a record in order only. The next coefficients are off by about 10⁵, so the scheme is not useful in practice without further stability work.

## Other matrix functions: φ-functions, cosine and sine

The same machinery gives certified few-product kernels for the other functions numerical libraries need. As before, each is certified by an interval Krawczyk existence proof and exact-rational verification (`verify.py`).

| function | products | matched through | best published with same products | θ (‖A‖₁ range) | float64 error at θ | certificate |
|---|---|---|---|---|---|---|
| φ₁(A) = Σ Aʲ/(j+1)! | 5 | **A²⁴** (24+) | A¹² (Paterson–Stockmeyer, e.g. Yang–Li arXiv:2101.09674) | 3.373 (PS T12: 0.417) | median 2.1u | [`cert/phi1_m5d24.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/phi1_m5d24.json) |
| φ₂(A) | 5 | **A²⁴** | A¹² | 3.687 (T12: 0.486) | median 5.9u | [`cert/phi2_m5d24.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/phi2_m5d24.json) |
| φ₃(A) | 5 | **A²⁴** | A¹² | 3.905 (T12: 0.551) | median 23u | [`cert/phi3_m5d24.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/phi3_m5d24.json) |
| cos(A), polynomial in B = A² | 5 | **A³¹** | A²⁴ (Seydaoğlu–Bader–Blanes–Casas, arXiv:2010.00465) | ‖B‖ ≤ 16.4 | **unstable** (10²–10³u) | [`cert/cos_m4d15.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/cos_m4d15.json) |
| sin(A) = A·S(A²) | 6 | **A³¹** | — | ‖B‖ ≤ 19.2 | **unstable** (10²u) | [`cert/sin_m4d15.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/sin_m4d15.json) |
| cos(A) | 6 | **A⁴³** | A³⁴ (Sastre–Ibáñez 2021) | — | order record only | [`cert/cos_m5d21.json`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/cos_m5d21.json) |

θ for these functions is a *forward* truncation threshold: the largest x with Σ_{j>d}|p_j − c_j|xʲ ≤ u·Σ|c_j|xʲ. It is not the backward-error θ used for exp.

**φ-functions.** We found no published few-product scheme beyond Paterson–Stockmeyer. Dense φ codes, e.g. ExponentialUtilities.jl via Al-Mohy & Liu (arXiv:2506.01193), use Padé evaluated by Paterson–Stockmeyer, or an augmented-matrix exponential. With 5 products the new kernels reach a θ about 7–8× larger than the degree-12 Taylor polynomial, which is about 3 fewer scaling/recovery steps. The measured float64 errors on random and non-normal 8×8 matrices are in [`results/phi_bench.txt`](results/phi_bench.txt). The φ₃ kernel was stability-tuned along its solution fibre, which reduced its error from about 100u to about 20u.

**Cosine and sine.** Dimension-optimal schemes in B = A² exist and are certified. Every parametrisation we sampled, however, suffers large cancellation at the nominal range: 10²–10³u, while Horner evaluation of the same truncation gives about 1u ([`cos_bench.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cos_bench.py), [`stab_rank.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/stab_rank.py)). They are therefore order records, not recommended kernels. Stable versions are open.

## Why five products is the sweet spot

For a large-norm matrix, scaling and squaring with an m-product kernel of threshold θ costs about `m − log₂θ + log₂‖A‖` products. The kernel-dependent part is `m − log₂θ`; lower is better:

| kernel | products m | θ (double) | m − log₂θ |
|---|---|---|---|
| T12 (PyTorch, BBC) | 4 | 0.2996 | 5.74 |
| T18 (PyTorch, BBC) | 5 | 1.0909 | 4.87 |
| Padé 13 (SciPy, MATLAB; solve counted as 4/3) | 7.33 | 5.3719 | 4.91 |
| 15+ (Sastre et al.) | 4 | 0.6764 | 4.56 |
| exact T30 (6 products, Jarlebring–Lorentzon) | 6 | 3.5397 | 4.18 |
| **24+ (this work)** | **5** | **2.5535** | **3.65** |
| ideal T35 (if a 35+ 6-product kernel existed) | 6 | ≈ 4.73 | ≈ 3.76 |
| ideal T48 (7 products) | 7 | ≈ 8.02 | ≈ 4.00 |
| ideal T63 (8 products) | 8 | ≈ 12.01 | ≈ 4.41 |

A kernel with m products can match at most about m² − 1 Taylor coefficients, because that set of polynomials has dimension m². Within that limit, **m = 5 minimises the cost**: even a hypothetical dimension-optimal 6-, 7- or 8-product kernel would be more expensive per unit of norm. The same ordering holds in single precision. The ideal rows use θ of the exact Taylor polynomial of that degree; this approximates what a "d+" kernel achieves.

## How the scheme was found

- **Search.** [`search2.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/search2.py) and [`collect.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/collect.py) run Levenberg–Marquardt with an analytic Jacobian over the *general* computational graph: every product multiplies two arbitrary linear combinations of all earlier nodes. Only the first 25 Taylor coefficients are imposed ("plus" mode). From random starts, 24+ solutions appear within seconds. This model is more general than the structured families used in earlier work.
- **Stability tuning.** The solutions form 18-dimensional fibres: many parameter sets give the *same* polynomial. [`fibre.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/fibre.py) descends a rounding-error majorant along the fibre, using projected gradient steps followed by a Gauss–Newton retraction. This reduces the error proxy of the best solution from 156 to 18; for comparison, T18 scores 20 at the same norm.
- **Sparsification.** [`sparsify.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/sparsify.py) then greedily forces coefficients to exactly zero inside the fibre, by homotopy, keeping the change that lowers the proxy most. This zeroed 10 of 43 coefficients and lowered the proxy further, to 11.7. Fewer terms mean less memory traffic in the linear combinations, and the measured error dropped from 6.6u to 4.2u.

## Timing

**Same-implementation comparison (quiet runner).** [`fair_bench.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/fair_bench.py) implements T18 and the 24+ kernel in *identical* NumPy code and times them on a GitHub Actions runner (AMD EPYC 9V74, 4 vCPU). Speedups of 24+ over T18, single-threaded: 0.93 (n = 64), 1.06 (128), 1.14 (256), **1.17 (512)**, 1.14 (1024). Multi-threaded: 1.07, 1.10, 1.08, 1.08 for n = 256…2048. Raw output: [`results/`](results/).

### PyTorch prototype timing

[`torch_cputime.py`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/torch_cputime.py) measures single-thread CPU time (minimum of 7 runs) for batches with ‖A‖₁ ∈ [2, 100]. It compares the pure-Python prototype `new_matrix_exp` (sparse kernel) with the native `torch.linalg.matrix_exp`. In float32 the prototype is **1.34–1.45× faster** for n = 64–512. In float64 the two are at parity (0.96–1.02×), because the prototype's Python-level linear combinations offset the 12% saving in matrix products; a native implementation would avoid that. Raw output: [`torch_cputime_sparse.txt`](torch_cputime_sparse.txt).

## Limitations

- The θ comparison is the standard backward-error criterion. Real error depends on conditioning and on the rounding behaviour of the coefficients, which is why we report a measured benchmark. SciPy's Padé-13 is slightly more accurate (median 5.4u in our benchmark) but costs about 1.6 more products per call (mean 9.90 products, counting its linear solve as 4/3 of a product).
- We have not proved that 25+ is impossible with 5 products. The dimension count makes it non-generic, but exp is a specific polynomial. Numerically, 300 random Levenberg–Marquardt starts for 25+ never converged: the best scaled residual was 5.7·10⁻⁹, against about 10⁻²⁹ for 24+, which converges from almost every start. A limit point cannot be excluded this way ([`sols/m5d25_evidence.log`](sols/m5d25_evidence.log)).
- The benchmark uses small (10×10) matrices so that the high-precision reference is cheap; the product counts do not depend on size.

## Reproduce

```sh
python3 -m venv .venv && .venv/bin/pip install numpy scipy mpmath
python3 verify.py cert/m5d24_best.json                    # exact check, ~1 s
.venv/bin/python refine.py sols/m5d24_fibre.json --idx 0 --dps 60 --out /tmp/c.json   # re-certify (Krawczyk)
.venv/bin/python bench.py cert/m5d24_sparse.json 2.5534 60 10  # accuracy and cost benchmark
.venv/bin/python search2.py -m 5 -d 24 --mode plus          # rediscover a 24+ scheme from scratch
```

## Provenance

This project, including the search, the certification, the write-up and the filed issues, was carried out by an AI agent (Anthropic Claude, running in Claude Code) working autonomously on behalf of the repository owner. Every claim is meant to be checkable without trusting that process: run `verify.py` (exact rational arithmetic) and `refine.py` (interval Krawczyk proof).

## Citation

Preprint (LaTeX, arXiv-ready): [`paper/preprint.pdf`](paper/preprint.pdf), source in [`paper/tex/`](paper/tex/), built by CI ([`paper.yml`](.github/workflows/paper.yml)). Technical note: [`paper/paper.pdf`](paper/paper.pdf). See [`CITATION.cff`](https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/CITATION.cff). License: MIT.
