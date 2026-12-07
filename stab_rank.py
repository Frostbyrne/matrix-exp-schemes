#!/usr/bin/env python3
"""Sample many plus-mode solutions and rank them by EMPIRICAL rounding error: float64 scheme
evaluation vs float64 Horner of the scheme's own polynomial (Horner ~ 1u), on random 8x8 matrices
with ||Y||_1 = theta/s, in units of u.  Keeps the best few.
usage: stab_rank.py -m 4 -d 15 --func sincB -s 16 --theta 19.2 --trials 300 --out sols/sin_ranked.json
"""
import argparse, json, time
import numpy as np
from search2 import Scheme, lm, target

ap = argparse.ArgumentParser()
ap.add_argument('-m', type=int, required=True); ap.add_argument('-d', type=int, required=True)
ap.add_argument('--func', required=True); ap.add_argument('-s', type=float, required=True)
ap.add_argument('--theta', type=float, required=True); ap.add_argument('--trials', type=int, default=200)
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--out', required=True)
a = ap.parse_args()
S = Scheme(a.m); t, w = target(a.m, a.d, a.s, a.func); rows = np.arange(a.d + 1)
rng = np.random.default_rng(a.seed)
U = 2.0 ** -53
mats = []
for i in range(6):
    Y = rng.normal(size=(8, 8)) if i % 2 == 0 else np.triu(rng.normal(size=(8, 8)) * 3)
    mats.append(Y * (a.theta / a.s) / np.linalg.norm(Y, 1))


def scheme_eval(th, Y):
    n = Y.shape[0]; B = [np.eye(n), Y, Y @ Y]
    for (p, nb) in S.layout:
        L = sum(th[p + j] * B[j] for j in range(nb)); R = sum(th[p + nb + j] * B[j] for j in range(nb))
        B.append(L @ R)
    c = th[S.nprod:]
    return sum(c[j] * B[j] for j in range(len(B)))


def horner(coef, Y):
    n = Y.shape[0]; X = coef[-1] * np.eye(n)
    for c in coef[-2::-1]: X = X @ Y + c * np.eye(n)
    return X


best = []; t0 = time.time()
for tr in range(a.trials):
    th, f = lm(S, rng.normal(size=S.npar), t, w, rows, iters=2000)
    if f > 1e-24: continue
    out, _ = S.eval(th, False)
    errs = []
    for Y in mats:
        H = horner(out, Y); X = scheme_eval(th, Y)
        errs.append(np.linalg.norm(X - H, 1) / np.linalg.norm(H, 1) / U)
    e = float(np.median(errs))
    best.append({'err_u': e, 's': a.s, 'theta': a.theta, 'params': [float(x) for x in th], 'f': f})
    best.sort(key=lambda z: z['err_u']); best = best[:10]
    print(f"[{time.time()-t0:.0f}s] trial {tr}: scheme rounding err {e:.1f}u  (best {best[0]['err_u']:.1f}u)", flush=True)
    json.dump({'m': a.m, 'd': a.d, 'mode': 'plus', 'func': a.func, 'sols': best}, open(a.out, 'w'))
