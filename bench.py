#!/usr/bin/env python3
"""Accuracy and cost benchmark: new 5-product 24+ kernel vs PyTorch's T18 (Bader-Blanes-Casas) vs
SciPy expm (Al-Mohy-Higham Pade 13), all with scaling and squaring, on matrices with 1-norms
spread over [0.5, 500].  Reference: mpmath expm at 50 digits.  Errors reported in units of u=2^-53.
Cost = number of matrix-matrix products (SciPy's linear solve counted as 4/3 product).
usage: bench.py cert.json theta_new [ntests] [n]
"""
import sys, math, json
import numpy as np
import mpmath as mp
import scipy.linalg
from expm_new import Kernel

mp.mp.dps = 50
U = 2.0 ** -53

# PyTorch compute_T18 coefficients (aten/src/ATen/native/LinearAlgebra.cpp)
B18 = np.array([
    [0., -1.00365581030144618291e-01, -8.02924648241156932449e-03, -8.92138498045729985177e-04, 0.],
    [0., 3.97849749499645077844e-01, 1.36783778460411720168e+00, 4.98289622525382669416e-01, -6.37898194594723280150e-04],
    [-1.09676396052962061844e+01, 1.68015813878906206114e+00, 5.71779846478865511061e-02, -6.98210122488052056106e-03, 3.34975017086070470649e-05],
    [-9.04316832390810593223e-02, -6.76404519071381882256e-02, 6.75961301770459654925e-02, 2.95552570429315521194e-02, -1.39180257516060693404e-05],
    [0., 0., -9.23364619367118555360e-02, -1.69364939002081722752e-02, -1.40086798182036094347e-05]])
THETA18 = 1.090863719290036


def T18(A):
    n = A.shape[0]
    I = np.eye(n); A2 = A @ A; A3 = A @ A2; A6 = A3 @ A3
    As = [I, A, A2, A3, A6]
    Bs = [sum(B18[i, j] * As[j] for j in range(5)) for i in range(5)]
    A9 = Bs[0] @ Bs[4] + Bs[3]
    return Bs[1] + (Bs[2] + A9) @ A9


def ss(A, kern, theta, nprod):
    nrm = np.linalg.norm(A, 1)
    j = max(0, math.ceil(math.log2(nrm / theta))) if nrm > theta else 0
    X = kern(A / 2.0 ** j)
    for _ in range(j):
        X = X @ X
    return X, nprod + j


def scipy_cost(A):
    # Al-Mohy & Higham 2009 for large norms: Pade 13 with theta13=5.371920351148152 (6 products + solve)
    nrm = np.linalg.norm(A, 1)
    j = max(0, math.ceil(math.log2(nrm / 5.371920351148152))) if nrm > 5.371920351148152 else 0
    return 6 + 4 / 3 + j


def ref(A):
    return np.array(mp.expm(mp.matrix(A.tolist())).tolist(), dtype=float)


if __name__ == '__main__':
    path = sys.argv[1]; thn = float(sys.argv[2])
    nt = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    K = Kernel(path)
    rng = np.random.default_rng(42)
    rows = []
    for t in range(nt):
        kind = t % 3
        if kind == 0: A = rng.normal(size=(n, n))
        elif kind == 1: A = np.triu(rng.normal(size=(n, n)) * 3)
        else: A = rng.normal(size=(n, n)) - 2 * np.eye(n)
        target = 10 ** rng.uniform(math.log10(0.5), math.log10(500))
        A *= target / np.linalg.norm(A, 1)
        E = ref(A); nE = np.linalg.norm(E, 1)
        Xn, cn = ss(A, K, thn, 5)
        Xt, ct = ss(A, T18, THETA18, 5)
        Xs = scipy.linalg.expm(A); cs = scipy_cost(A)
        # condition-scaled: relative errors
        en = np.linalg.norm(Xn - E, 1) / nE / U
        et = np.linalg.norm(Xt - E, 1) / nE / U
        es = np.linalg.norm(Xs - E, 1) / nE / U
        rows.append((target, cn, ct, cs, en, et, es))
        print(f"norm {target:8.2f}: products new {cn:2d} T18 {ct:2d} scipy {cs:5.2f} | err/u new {en:9.1f} T18 {et:9.1f} scipy {es:9.1f}", flush=True)
    R = np.array(rows)
    print(f"MEAN products: new {R[:,1].mean():.2f}  T18 {R[:,2].mean():.2f}  scipy {R[:,3].mean():.2f}")
    print(f"MEDIAN err/u: new {np.median(R[:,4]):.1f}  T18 {np.median(R[:,5]):.1f}  scipy {np.median(R[:,6]):.1f}")
    print(f"error ratio new/T18 median {np.median(R[:,4]/R[:,5]):.2f}")
