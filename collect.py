#!/usr/bin/env python3
"""Collect many converged schemes for (m, d, mode); report theta and coefficient size."""
import sys, json, argparse, time, math
import numpy as np
import mpmath as mp
from search2 import Scheme, lm, target
from theta import theta

ap = argparse.ArgumentParser()
ap.add_argument('-m', type=int, required=True)
ap.add_argument('-d', type=int, required=True)
ap.add_argument('--mode', default='plus')
ap.add_argument('-s', type=float, default=None)
ap.add_argument('--trials', type=int, default=50)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--iters', type=int, default=2000)
ap.add_argument('--out', required=True)
a = ap.parse_args()
s = a.s if a.s else max(1.0, a.d / 2.718)
S = Scheme(a.m)
t, w = target(a.m, a.d, s)
rows = np.arange(S.N) if a.mode == 'exact' else np.arange(a.d + 1)
rng = np.random.default_rng(a.seed)
sols = []
best_f = float('inf')
t0 = time.time()
for tr in range(a.trials):
    th = rng.normal(size=S.npar)
    th, f = lm(S, th, t, w, rows, iters=a.iters)
    if f < best_f:
        best_f = f
        print(f"[{time.time()-t0:.0f}s] trial {tr}: best f={f:.3e}", flush=True)
    if f > 1e-22:
        continue
    out, _ = S.eval(th, False)
    # relative error of coefficient k vs Taylor 1/k!  (scaled = out_k/w_k - 1)
    rel = out / w - 1.0
    p = [mp.mpf(1) / mp.factorial(k) if k <= a.d else mp.mpf(out[k]) / mp.mpf(s) ** k for k in range(S.N)]
    th_ = float(theta(p))
    sol = {'trial': tr, 'f': f, 'theta': th_, 'maxpar': float(np.max(np.abs(th))),
           'rel_tail': [float(x) for x in rel[a.d + 1:]], 's': s, 'params': [float(x) for x in th], 'poly': [mp.nstr(x, 30) for x in p]}
    sols.append(sol)
    print(f"[{time.time()-t0:.0f}s] trial {tr}: theta={th_:.5f} maxpar={sol['maxpar']:.2e} tail0={sol['rel_tail'][:3] if sol['rel_tail'] else None}", flush=True)
    json.dump({'m': a.m, 'd': a.d, 'mode': a.mode, 'sols': sols}, open(a.out, 'w'))
