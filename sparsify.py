#!/usr/bin/env python3
"""Greedy sparsification inside the solution fibre.

Start from a plus-mode solution. Repeatedly try to force one more coefficient to exactly zero while
keeping the d+1 matching equations, by homotopy  theta_j -> (1-lam) theta_j  (LM on the joint system).
Among all candidates that succeed, keep the one with the smallest rounding proxy; stop when no
candidate succeeds, or when the proxy would exceed `--maxproxy`.
usage: sparsify.py in.json theta out.json [--maxproxy 40]
"""
import sys, json, math, argparse
import numpy as np
from search2 import Scheme, target
from stabopt import majorant_proxy


def solve_with_zeros(S, th0, zeros, t, w, rows, iters=300):
    """LM on F(theta)=0 with theta[zeros]=0 enforced (free params only)."""
    free = np.array([i for i in range(S.npar) if i not in zeros])
    th = th0.copy(); th[list(zeros)] = 0.0
    lam = 1e-3

    def res(th, jac=True):
        out, J = S.eval(th, jac)
        r = (out[rows] - t[rows]) / w[rows]
        return r, (J[rows][:, free] / w[rows, None] if jac else None)
    r, J = res(th); f = r @ r
    for it in range(iters):
        A = J.T @ J; g = J.T @ r
        dg = np.diag(A).copy() + 1e-12
        while True:
            try:
                delta = np.linalg.solve(A + lam * np.diag(dg), -g)
            except np.linalg.LinAlgError:
                lam *= 10; continue
            thn = th.copy(); thn[free] += delta
            rn, _ = res(thn, False); fn = rn @ rn
            if np.isfinite(fn) and fn < f:
                th, f = thn, fn; r, J = res(th); lam = max(lam / 3, 1e-15); break
            lam *= 4
            if lam > 1e12:
                return th, f
        if f < 1e-28:
            break
    return th, f


def try_zero(S, th, zeros, j, t, w, rows, nsteps=8):
    """homotopy: shrink theta_j to zero in nsteps, re-solving each time."""
    cur = th.copy()
    v0 = cur[j]
    for k in range(1, nsteps + 1):
        lamk = k / nsteps
        cand = cur.copy(); cand[j] = (1 - lamk) * v0
        # enforce: treat j as fixed at its current homotopy value
        free = [i for i in range(S.npar) if i not in zeros and i != j]
        fixed_val = cand[j]
        z = set(zeros) | {j}
        cand2, f = solve_with_zeros_fixed(S, cand, z, {j: fixed_val}, t, w, rows)
        if f > 1e-24:
            return None
        cur = cand2
    cur[j] = 0.0
    return cur


def solve_with_zeros_fixed(S, th0, fixedset, fixedvals, t, w, rows):
    th = th0.copy()
    for i in fixedset:
        th[i] = fixedvals.get(i, 0.0)
    free = np.array([i for i in range(S.npar) if i not in fixedset])
    lam = 1e-3

    def res(th, jac=True):
        out, J = S.eval(th, jac)
        r = (out[rows] - t[rows]) / w[rows]
        return r, (J[rows][:, free] / w[rows, None] if jac else None)
    r, J = res(th); f = r @ r
    for it in range(300):
        A = J.T @ J; g = J.T @ r
        dg = np.diag(A).copy() + 1e-12
        while True:
            try:
                delta = np.linalg.solve(A + lam * np.diag(dg), -g)
            except np.linalg.LinAlgError:
                lam *= 10; continue
            thn = th.copy(); thn[free] += delta
            rn, _ = res(thn, False); fn = rn @ rn
            if np.isfinite(fn) and fn < f:
                th, f = thn, fn; r, J = res(th); lam = max(lam / 3, 1e-15); break
            lam *= 4
            if lam > 1e12:
                return th, f
        if f < 1e-28:
            break
    return th, f


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('theta', type=float); ap.add_argument('out')
    ap.add_argument('--maxproxy', type=float, default=40.0)
    a = ap.parse_args()
    D = json.load(open(a.inp))
    m, d = D['m'], D['d']; s = float(D['s'])
    S = Scheme(m)
    th = np.array([float(v) for v in D['params']])
    t, w = target(m, d, s, D.get('func', 'exp')); rows = np.arange(d + 1)
    x = a.theta / s
    E = math.exp(a.theta)
    zeros = set(i for i in range(S.npar) if th[i] == 0.0)
    print(f"start: proxy {majorant_proxy(S, th, x)/E:.1f}, zeros {len(zeros)}", flush=True)
    while True:
        best = None
        for j in range(S.npar):
            if j in zeros: continue
            cand = try_zero(S, th, zeros, j, t, w, rows)
            if cand is None: continue
            pr = majorant_proxy(S, cand, x) / E
            if best is None or pr < best[0]:
                best = (pr, j, cand)
        if best is None or best[0] > a.maxproxy:
            print("stop:", "no candidate" if best is None else f"best proxy {best[0]:.1f} > max")
            break
        pr, j, th = best
        zeros.add(j)
        print(f"zeroed param {j}: proxy {pr:.1f}, zeros {len(zeros)}, nonzero {S.npar - len(zeros)}", flush=True)
        json.dump({'m': m, 'd': d, 'mode': 'plus', 'zeros': sorted(zeros),
                   'sols': [{'theta': a.theta, 's': s, 'params': [float(v) for v in th], 'proxy': pr}]},
                  open(a.out, 'w'))
