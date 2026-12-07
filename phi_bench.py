#!/usr/bin/env python3
"""Float64 accuracy of the certified phi_k kernels at ||A||_1 = theta (and theta/2):
relative 1-norm error vs an mpmath reference sum_j A^j/(j+k)! (60 terms, 40 digits), in units of u."""
import json, sys
import numpy as np
import mpmath as mp
from expm_new import Kernel

mp.mp.dps = 40
U = 2.0 ** -53


def ref_phi(A, k, terms=80):
    M = mp.matrix(A.tolist()); n = A.shape[0]
    S = mp.zeros(n); P = mp.eye(n)
    for j in range(terms):
        S += P / mp.factorial(j + k); P = P * M
    return np.array(S.tolist(), dtype=float)


rng = np.random.default_rng(5)
for k in (1, 2, 3):
    K = Kernel(f'cert/phi{k}_m5d24.json')
    th = json.load(open(f'cert/phi{k}_m5d24.json'))['theta_fwd']
    for frac in (1.0, 0.5):
        errs = []
        for t in range(9):
            kind = t % 3
            A = rng.normal(size=(8, 8)) if kind == 0 else (np.triu(rng.normal(size=(8, 8)) * 3) if kind == 1 else -np.abs(rng.normal(size=(8, 8))))
            A *= frac * th / np.linalg.norm(A, 1)
            R = ref_phi(A, k); X = K(A)
            errs.append(np.linalg.norm(X - R, 1) / np.linalg.norm(R, 1) / U)
        print(f"phi{k}: ||A||={frac*th:.3f}  err/u median {np.median(errs):6.1f}  max {np.max(errs):7.1f}", flush=True)
