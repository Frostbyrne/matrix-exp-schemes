I'm sharing a result that falls within GraphMatFun's scope, in case it is useful as a reference graph.

**Result.** A degree-optimal (DegOpt-form) graph with **5 multiplications** whose output polynomial (degree 32) agrees with the Taylor series of `exp(x)` **through x^24**, a "24+" approximant. As far as I can tell, the best published 5-multiplication approximant is 21+ (Sastre–Ibáñez–Defez 2019; also used in arXiv:2404.12789 and arXiv:2512.20777). 25 matched coefficients equals the dimension m² = 25 of the 5-multiplication polynomial set (Jarlebring & Lorentzon, arXiv:2504.01500). As for 3 multiplications (T8) and 4 (15+), it appears to be the maximum.

**Form.** With `Y = A/s`, `s = 8.830022075055188…`:
`B0=I, B1=Y, B2=Y*Y`, then `B_{k+1} = (Σ_{j≤k} a_kj B_j)(Σ_{j≤k} b_kj B_j)` for k = 2..5, output `Σ_{j≤6} c_j B_j`.
The 43 coefficients, to 60 digits, are in https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/m5d24_best.json.

**Evidence.**
- Exact-rational expansion of the published decimals gives `max_{k≤24} |p_k k! − 1| = 1.3e-59` (`verify.py`, pure Python).
- An interval Krawczyk test proves that an exact real solution exists within 1e-30 of the published coefficients (`refine.py`).
- The tail coefficients x^25..x^27 differ from 1/k! by +2.9%, +7.4% and +7.4%. The backward-error threshold is θ = 2.5535 for u = 2^-53, against 1.0909 for T18, and 5.3225 for u = 2^-24.
- The coefficients were chosen within the 18-dimensional solution fibre to minimise a rounding-error majorant. On a 60-matrix scaling-and-squaring benchmark the scheme uses 11.8% fewer products than T18 and has lower median error (6.6u vs 15.2u).

**Method.** Levenberg–Marquardt over the general DegOpt parametrisation, imposing only the first d+1 coefficients, followed by projected-gradient descent along the solution fibre for stability. Everything is in the repository linked above, with reproduction commands.

I'd welcome corrections if this is already known. I'd also be glad to provide the graph in GraphMatFun's own format if there is a preferred export convention.
