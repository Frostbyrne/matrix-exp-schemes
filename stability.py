#!/usr/bin/env python3
"""Floating-point stability of a kernel: relative error of the float64 kernel evaluation vs the
exact (mpmath) value of the same polynomial, and vs exp(A), for random matrices of norm ~theta.
usage: stability.py cert.json [theta] [ntests]
"""
import sys, json, math
import numpy as np
import mpmath as mp
from expm_new import Kernel
import scipy.linalg

mp.mp.dps = 40
path = sys.argv[1]
theta = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
nt = int(sys.argv[3]) if len(sys.argv) > 3 else 12
K = Kernel(path)
D = json.load(open(path))
rng = np.random.default_rng(0)
u = 2.0 ** -53
errs_k, errs_s = [], []
n = 8
for t in range(nt):
    kind = t % 3
    if kind == 0:
        A = rng.normal(size=(n, n))
    elif kind == 1:
        A = np.triu(rng.normal(size=(n, n)) * 3)
    else:
        A = -np.abs(rng.normal(size=(n, n)))
    A *= theta / np.linalg.norm(A, 1)
    E = np.array(mp.expm(mp.matrix(A.tolist())).tolist(), dtype=float)
    X = K(A)
    S = scipy.linalg.expm(A)
    ek = np.linalg.norm(X - E, 1) / np.linalg.norm(E, 1)
    es = np.linalg.norm(S - E, 1) / np.linalg.norm(E, 1)
    errs_k.append(ek / u); errs_s.append(es / u)
print(f"{path}: kernel err/u median {np.median(errs_k):.1f} max {np.max(errs_k):.1f} | scipy expm err/u median {np.median(errs_s):.1f} max {np.max(errs_s):.1f}")
