#!/usr/bin/env python3
"""Numerical search for polynomial evaluation schemes with m nonscalar (matrix) products.

Model (Paterson-Stockmeyer / computational-graph model):
  B0 = I, B1 = A, P1 = A^2 (WLOG),
  P_k = (sum_j a_kj B_j) * (sum_j b_kj B_j)  for k = 2..m, over all earlier B_j,
  out = sum_j c_j B_j.
Target: polynomial with coefficients t_0..t_d (scaled variable x = s*y to balance magnitudes).
mode 'exact': out must equal target exactly (coeffs > d must vanish)
mode 'plus' : out must match coefficients 0..d only (higher terms free)
Output coefficients c are eliminated by linear least squares (variable projection).
"""
import sys, math, json, argparse, time
import numpy as np
from scipy.optimize import least_squares


def build(params, m, N):
    """Return basis matrix (nb x N) of polynomials given product parameters."""
    B = [np.zeros(N), np.zeros(N), np.zeros(N)]
    B[0][0] = 1.0
    B[1][1] = 1.0
    B[2][2] = 1.0
    p = 0
    for k in range(2, m + 1):
        nb = len(B)
        a = params[p:p + nb]; p += nb
        b = params[p:p + nb]; p += nb
        L = np.zeros(N); R = np.zeros(N)
        for j in range(nb):
            L += a[j] * B[j]
            R += b[j] * B[j]
        P = np.convolve(L, R)[:N]
        B.append(P)
    return np.array(B)


def nparams(m):
    return sum(2 * (k + 1) for k in range(2, m + 1))


def residual_fn(m, target, rows):
    N = 2 ** m + 1
    t = target[rows]

    def f(params):
        Bm = build(params, m, N)[:, rows].T  # rows x nb
        c, *_ = np.linalg.lstsq(Bm, t, rcond=None)
        return Bm @ c - t
    return f


def taylor_exp(d, s):
    return np.array([s ** k / math.factorial(k) for k in range(d + 1)])


def run(m, d, mode, s, trials, seed, tol, func='exp'):
    N = 2 ** m + 1
    rng = np.random.default_rng(seed)
    tgt = np.zeros(N)
    if func == 'exp':
        tgt[:d + 1] = taylor_exp(d, s)
    else:
        raise ValueError(func)
    rows = np.arange(N) if mode == 'exact' else np.arange(d + 1)
    f = residual_fn(m, tgt, rows)
    best = None
    npar = nparams(m)
    for tr in range(trials):
        x0 = rng.normal(size=npar) * rng.choice([0.3, 1.0, 2.0])
        try:
            r = least_squares(f, x0, method='trf', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=300 * npar)
        except Exception as e:
            print("ERR", e); continue
        val = np.linalg.norm(r.fun)
        if best is None or val < best[0]:
            best = (val, r.x.copy())
            print(f"trial {tr}: residual {val:.3e}", flush=True)
        if val < tol:
            break
    return best


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('-m', type=int, required=True)
    ap.add_argument('-d', type=int, required=True)
    ap.add_argument('--mode', default='exact')
    ap.add_argument('-s', type=float, default=None)
    ap.add_argument('--trials', type=int, default=50)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--tol', type=float, default=1e-13)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    s = a.s if a.s else max(1.0, a.d / 2.718)
    best = run(a.m, a.d, a.mode, s, a.trials, a.seed, a.tol)
    print("BEST", best[0])
    if a.out:
        json.dump({'m': a.m, 'd': a.d, 'mode': a.mode, 's': s, 'residual': best[0], 'params': list(best[1])}, open(a.out, 'w'))
