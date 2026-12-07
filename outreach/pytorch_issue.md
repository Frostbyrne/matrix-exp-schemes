### 🚀 The feature, motivation and pitch

`torch.linalg.matrix_exp` currently uses Bader–Blanes–Casas Taylor kernels up to T18 (5 matmuls, θ₁₈ = 1.0909 in float64 and 3.0101 in float32), followed by scaling and squaring. I found and certified a **5-matmul kernel that matches the Taylor series of exp through degree 24** ("24+"; degree-32 polynomial). It is a drop-in replacement for `compute_T18`:

| | T18 (current) | 24+ kernel |
|---|---|---|
| matmuls in kernel | 5 | 5 |
| θ, float64 (u=2⁻⁵³) | 1.0909 | **2.5535** |
| θ, float32 (u=2⁻²⁴) | 3.0101 | **5.3225** |

Because θ is larger, every input with ‖A‖₁ > θ₁₈ needs about **1.2 fewer squarings in float64** (log₂(2.5535/1.0909)) and about 0.8 fewer in float32. In other words, roughly one less matmul per `matrix_exp` call for moderate and large norms. The backward pass benefits as well, since it runs matrix_exp on a 2n×2n block matrix.

The coefficients were also chosen to minimise rounding error and then sparsified (33 nonzero coefficients). In a 60-matrix float64 benchmark (norms 0.5–500, reference mpmath at 50 digits), the median relative error is **4.2u versus 15.2u for T18**; SciPy's Padé-13 gives 5.4u. Mean matmuls are 8.32 versus 9.43.

CPU time of a *pure-Python* prototype against the native `torch.linalg.matrix_exp` (single thread, minimum of 7 runs, ‖A‖₁ ∈ [2, 100], n = 64–512): **1.34–1.45× faster in float32**, and parity in float64 (0.96–1.02×). In float64 the Python-level linear combinations still eat the matmul saving; a native implementation in `LinearAlgebra.cpp` should recover it.

**Scheme** (all real coefficients, 43 of them):
```
Y  = A / s,  s = 8.830022075055188…
B0 = I, B1 = Y, B2 = Y @ Y
B_{k+1} = (Σ_{j≤k} a_kj B_j) @ (Σ_{j≤k} b_kj B_j),  k = 2..5
exp(A) ≈ Σ_{j≤6} c_j B_j
```
Coefficients, a certificate and a verifier are in https://github.com/Frostbyrne/matrix-exp-schemes:
- `cert/m5d24_sparse.json` has the coefficients to 60 digits. A ready-to-paste ATen version is `outreach/compute_T24p.cpp`.
- `verify.py` expands the scheme in exact rational arithmetic: max_{k≤24} |p_k·k! − 1| = 1.3e-59.
- `refine.py` gives an interval Krawczyk proof that an exact real solution exists near the published values.
- `theta.py` computes θ. It reproduces PyTorch's θ₁₈ = 1.090863719… exactly.
- `torch_bench.py` is a batched PyTorch prototype `new_matrix_exp`, with an accuracy comparison against `torch.linalg.matrix_exp`.

The best previously published 5-product approximant I'm aware of is 21+ (Sastre–Ibáñez–Defez 2019). 25 matched coefficients equals the dimension (5² = 25) of the set of polynomials computable with 5 products (Jarlebring & Lorentzon, arXiv:2504.01500).

The change would be local to `aten/src/ATen/native/LinearAlgebra.cpp`: replace `compute_T18` and its θ entries in `thetas_float`/`thetas_double`. I'm happy to help with a PR if maintainers think this is worthwhile.

### Alternatives

Keep T18. The 24+ kernel uses the same number of matmuls; it needs a few more (O(n²), elementwise) linear combinations and one or two more n×n temporaries.

### Additional context

The product-count and accuracy figures above are hardware-independent. The timings were taken on a heavily shared machine using process CPU time; `torch_cputime.py` reproduces them.
