#!/usr/bin/env python3
"""Stability optimisation within the solution fibre.

Rounding-error proxy ("majorant ratio"): evaluate the scheme with every linear combination replaced
by sum |coef| * majorant(B_j) at x = theta, products multiplying majorants; additionally accumulate the
rounding contribution of each intermediate (u * majorant of that node, propagated by the downstream
majorant sensitivity).  We minimise  phi = log(sum of node-contributions / e^theta)
subject to the 25 matching equations, using SLSQP over all parameters.
usage: stabopt.py cert.json theta out.json
"""
import sys, json, math
import numpy as np
from scipy.optimize import minimize
from search2 import Scheme, target


def majorant_proxy(S, th, x):
    """Return proxy for relative rounding error amplification at |A| = x (in scaled variable)."""
    # node majorants
    M = [1.0, x, x * x]
    contrib = [0.0, 0.0, x * x]  # rounding of A^2 product ~ its majorant
    # Each new node's error propagates linearly downstream; compute forward with sensitivities
    # via simple approach: total error estimate E_k for each node (absolute), propagate.
    E = [0.0, 0.0, x * x]  # absolute error bound / u for B0,B1,B2
    for (p, nb) in S.layout:
        a = th[p:p + nb]; b = th[p + nb:p + 2 * nb]
        ML = sum(abs(a[j]) * M[j] for j in range(nb)); MR = sum(abs(b[j]) * M[j] for j in range(nb))
        EL = sum(abs(a[j]) * E[j] for j in range(nb)) + ML  # + rounding in the combination
        ER = sum(abs(b[j]) * E[j] for j in range(nb)) + MR
        M.append(ML * MR)
        E.append(EL * MR + ML * ER + ML * MR)
    c = th[S.nprod:]
    Mout = sum(abs(c[j]) * M[j] for j in range(len(M)))
    Eout = sum(abs(c[j]) * E[j] for j in range(len(E))) + Mout
    return Eout


def proxy_T18(x):
    """Same proxy for PyTorch's T18 kernel (unscaled variable, |A| = x)."""
    from bench import B18
    M = [1.0, x, x * x]; E = [0.0, 0.0, x * x]
    M.append(x * M[2]); E.append(E[2] * x + M[3])
    M.append(M[3] ** 2); E.append(2 * E[3] * M[3] + M[4])
    MB = [sum(abs(B18[i, j]) * M[j] for j in range(5)) for i in range(5)]
    EB = [sum(abs(B18[i, j]) * E[j] for j in range(5)) + MB[i] for i in range(5)]
    M9 = MB[0] * MB[4] + MB[3]; E9 = EB[0] * MB[4] + MB[0] * EB[4] + MB[0] * MB[4] + EB[3] + M9
    ML = MB[2] + M9; EL = EB[2] + E9 + ML
    Mo = MB[1] + ML * M9; Eo = EB[1] + EL * M9 + ML * E9 + ML * M9 + Mo
    return Eo


if __name__ == '__main__':
    D = json.load(open(sys.argv[1])); theta = float(sys.argv[2])
    m, d = D['m'], D['d']; s = float(D['s'])
    S = Scheme(m)
    th0 = np.array([float(v) for v in D['params']])
    x = theta / s
    print(f"T18 proxy at its theta 1.0909: {proxy_T18(1.0909) / math.exp(1.0909):.1f}; at 2.5: {proxy_T18(2.5)/math.exp(2.5):.1f}")
    print(f"initial proxy: {majorant_proxy(S, th0, x) / math.exp(theta):.1f}")
    t, w = target(m, d, s)
    rows = np.arange(d + 1)

    def cons(th):
        out, _ = S.eval(th, False)
        return (out[rows] - t[rows]) / w[rows]

    def cons_jac(th):
        _, J = S.eval(th, True)
        return J[rows] / w[rows, None]

    obj = lambda th: math.log(majorant_proxy(S, th, x))
    r = minimize(obj, th0, method='SLSQP', constraints=[{'type': 'eq', 'fun': cons, 'jac': cons_jac}],
                 options={'maxiter': 2000, 'ftol': 1e-14})
    th = r.x
    print(f"optimised proxy: {majorant_proxy(S, th, x) / math.exp(theta):.1f}  constraint resid {np.linalg.norm(cons(th)):.2e}  ({r.message})")
    json.dump({'m': m, 'd': d, 'mode': 'plus', 'sols': [{'theta': theta, 's': s, 'params': list(th), 'f': float(np.sum(cons(th) ** 2))}]},
              open(sys.argv[3], 'w'))
