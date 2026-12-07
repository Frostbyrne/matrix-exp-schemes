#!/usr/bin/env python3
"""Reference implementation: matrix exponential via the 5-product 24+ kernel + scaling and squaring.

Kernel: Y = A/s (s = scheme scaling), B0=I, B1=Y, B2=Y@Y, P_k = (sum a_kj B_j)(sum b_kj B_j) k=2..5,
out = sum c_j B_j.  Matches exp Taylor coefficients through degree 24 (certified); 5 matrix products.
"""
import json, math, sys
import numpy as np


class Kernel:
    def __init__(self, path):
        D = json.load(open(path))
        self.m, self.d = D['m'], D['d']
        self.s = float(D['s'])
        self.th = np.array([float(x) for x in D['params']])
        self.theta = D.get('theta_bwd')
        lay = []; p = 0
        for k in range(2, self.m + 1):
            nb = k + 1; lay.append((p, nb)); p += 2 * nb
        self.layout, self.nprod = lay, p

    def __call__(self, A):
        n = A.shape[0]
        Y = A / self.s
        B = [np.eye(n), Y, Y @ Y]
        th = self.th
        for (p, nb) in self.layout:
            a = th[p:p + nb]; b = th[p + nb:p + 2 * nb]
            L = sum(a[j] * B[j] for j in range(nb))
            R = sum(b[j] * B[j] for j in range(nb))
            B.append(L @ R)
        c = th[self.nprod:]
        return sum(c[j] * B[j] for j in range(len(B)))


def expm_ss(A, kern, theta):
    nrm = np.linalg.norm(A, 1)
    j = max(0, int(math.ceil(math.log2(nrm / theta)))) if nrm > theta else 0
    X = kern(A / 2 ** j)
    for _ in range(j):
        X = X @ X
    return X, kern.m + j
