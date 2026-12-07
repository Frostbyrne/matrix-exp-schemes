#!/usr/bin/env python3
"""Apples-to-apples timing: PyTorch's T18 kernel and the sparse 24+ kernel implemented in the SAME
NumPy style (in-place axpy combinations, identity terms on the diagonal), each with scaling and
squaring at its own theta.  Matrices with 1-norms log-uniform in [lo, hi].
usage: fair_bench.py [sizes] [lo] [hi]
"""
import sys, json, math, time
import numpy as np
from bench import B18, THETA18

D = json.load(open('cert/m5d24_sparse.json'))
S24 = float(D['s']); TH = [float(x) for x in D['params']]
THETA24 = 2.5534
LAY = []; p = 0
for k in range(2, 6):
    nb = k + 1; LAY.append((p, nb)); p += 2 * nb
NPROD = p


def comb(coefs, mats, n):
    """sum coefs[j]*mats[j], mats[0] is the identity (None)."""
    out = None
    for j in range(1, len(coefs)):
        c = coefs[j]
        if c == 0.0: continue
        if out is None: out = c * mats[j]
        else: out += c * mats[j]
    if out is None: out = np.zeros((n, n))
    if coefs[0] != 0.0:
        out[np.diag_indices(n)] += coefs[0]
    return out


def k24(A):
    n = A.shape[0]
    Y = A / S24
    B = [None, Y, Y @ Y]
    for (p, nb) in LAY:
        B.append(comb(TH[p:p + nb], B, n) @ comb(TH[p + nb:p + 2 * nb], B, n))
    return comb(TH[NPROD:], B, n)


def k18(A):
    n = A.shape[0]
    A2 = A @ A; A3 = A @ A2; A6 = A3 @ A3
    M = [None, A, A2, A3, A6]
    Bs = [comb(B18[i], M, n) for i in range(5)]
    A9 = Bs[0] @ Bs[4]; A9 += Bs[3]
    Bs[2] += A9
    out = Bs[2] @ A9; out += Bs[1]
    return out


def ss(A, kern, theta):
    nrm = np.linalg.norm(A, 1)
    j = max(0, math.ceil(math.log2(nrm / theta))) if nrm > theta else 0
    X = kern(A / 2.0 ** j)
    for _ in range(j):
        X = X @ X
    return X, 5 + j


if __name__ == '__main__':
    sizes = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [128, 256]
    lo = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    hi = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
    rng = np.random.default_rng(7)
    for n in sizes:
        nm = 12
        mats = []
        for i in range(nm):
            A = rng.normal(size=(n, n)); A *= 10 ** rng.uniform(math.log10(lo), math.log10(hi)) / np.linalg.norm(A, 1)
            mats.append(A)
        tt = {}; pc = {}
        for name, kern, th in [('T18', k18, THETA18), ('24+', k24, THETA24)]:
            ss(mats[0], kern, th)
            best = float('inf'); prods = 0
            for r in range(3):
                t0 = time.perf_counter()
                prods = 0
                for A in mats:
                    _, pr = ss(A, kern, th); prods += pr
                best = min(best, time.perf_counter() - t0)
            tt[name] = best; pc[name] = prods / nm
        # agreement check
        d = max(np.linalg.norm(ss(A, k18, THETA18)[0] - ss(A, k24, THETA24)[0], 1) / np.linalg.norm(ss(A, k24, THETA24)[0], 1) for A in mats[:3])
        print(f"n={n:5d}: T18 {tt['T18']*1e3:9.1f} ms ({pc['T18']:.2f} products)  24+ {tt['24+']*1e3:9.1f} ms ({pc['24+']:.2f} products)  speedup {tt['T18']/tt['24+']:.3f}  [max rel diff {d:.1e}]", flush=True)
