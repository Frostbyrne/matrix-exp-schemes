#!/usr/bin/env python3
"""Float64 accuracy of the cos/sin kernels (4 products in B = A^2).
cos(A) = C(B) (5 products total), sin(A) = A @ S(B) (6 products total).
Reference: mpmath series at 40 digits. Errors in units of u."""
import json, sys, math
import numpy as np
import mpmath as mp
from expm_new import Kernel

mp.mp.dps = 40
U = 2.0 ** -53


def ref(A, kind, terms=60):
    M = mp.matrix(A.tolist()); n = A.shape[0]
    S = mp.zeros(n); P = mp.eye(n) if kind == 'cos' else M
    B = M * M
    for j in range(terms):
        S += (-1) ** j * P / mp.factorial(2 * j + (0 if kind == 'cos' else 1)); P = P * B
    return np.array(S.tolist(), dtype=float)


def run(path, kind, thetaB, rng):
    K = Kernel(path)
    for frac in (1.0, 0.5):
        errs = []
        for t in range(9):
            k = t % 3
            A = rng.normal(size=(8, 8)) if k == 0 else (np.triu(rng.normal(size=(8, 8)) * 3) if k == 1 else rng.normal(size=(8, 8)) - 2 * np.eye(8))
            A *= frac * math.sqrt(thetaB) / np.linalg.norm(A, 1)
            B = A @ A
            X = K(B) if kind == 'cos' else A @ K(B)
            R = ref(A, kind)
            errs.append(np.linalg.norm(X - R, 1) / np.linalg.norm(R, 1) / U)
        print(f"{kind} [{path}]: ||A|| = {frac*math.sqrt(thetaB):.3f}  err/u median {np.median(errs):7.1f}  max {np.max(errs):8.1f}", flush=True)


if __name__ == '__main__':
    rng = np.random.default_rng(9)
    for a in sys.argv[1:]:
        path, kind, th = a.split(':')
        run(path, kind, float(th), rng)
