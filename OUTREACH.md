# Outreach log

| date | target | item | status |
|---|---|---|---|
| 2026-12-07 | https://github.com/Frostbyrne/matrix-exp-schemes | repo: description, topics, README, CITATION.cff, LICENSE | done |
| 2026-12-07 | https://frostbyrne.github.io/matrix-exp-schemes/ | Pages write-up (claim, evidence, limitations) | done |
| 2026-12-07 | https://github.com/Frostbyrne/matrix-exp-schemes/releases/tag/v1.0 | tagged release v1.0 | done |
| 2026-12-07 | https://github.com/matrixfunctions/GraphMatFun.jl/issues/91 | reference-graph report to the computational-graphs-for-matrix-functions project (Jarlebring group); follow-up comment with 6-product 35+ | filed |
| 2026-12-07 | https://github.com/pytorch/pytorch/issues/208398 | feature proposal: replace `compute_T18` with the sparse 24+ kernel (body: `outreach/pytorch_issue.md`) | filed; triaged by maintainers (labels: triaged, enhancement, module: linear algebra, module: performance); follow-up comment with quiet-runner same-implementation timings |
| 2026-12-07 | https://github.com/Frostbyrne/matrix-exp-schemes/releases/tag/v1.1 | release v1.1 (sparse kernel, 4.2u median error) | done |

## Drafts that need the user (not filed by the agent)

### 1. arXiv preprint (needs the user's arXiv account/endorsement; category math.NA)
Title: *A five-product matrix-exponential kernel of order 24+, and the cost-optimal number of products in scaling and squaring*.
Content: README.md is the outline. Main claims: the 24+ kernel (certified), θ values, the fibre stability optimisation, the observation that m − log₂θ(T_{m²−1}+) is minimised at m = 5 in both double and single precision, and the benchmark.

### 2. Short e-mail to the authors whose open problem/table this extends (sending as the user is an identity decision)
To: Elias Jarlebring (KTH), Jorge Sastre (UPV), Sergio Blanes (UPV).
Subject: 5-product exp Taylor approximant of order 24+ (certified), may interest you

> Dear Prof. ___,
> Your work on evaluating matrix polynomials with few products (arXiv:2504.01500 / Sastre–Ibáñez–Defez 2019 / Bader–Blanes–Casas 2019) prompted a search over general 5-product graphs imposing only the leading Taylor coefficients. It found a real scheme matching exp through degree 24 (θ = 2.5535 at u = 2^-53). The best I could find in the literature is 21+. Coefficients, an exact-rational verifier and an interval Krawczyk existence proof are at https://github.com/Frostbyrne/matrix-exp-schemes. I'd be grateful to hear if this is already known or flawed.

## Email outreach (monitor, user-approved 2026-12-07)
| 2026-12-07 | jsastrem@upv.es, cc jjibanez@dsic.upv.es | 5-product exp Taylor approximant of order 24+ (certified) | sent |
| 2026-12-07 | Jarlebring (KTH) | skipped: no confirmed public address |
