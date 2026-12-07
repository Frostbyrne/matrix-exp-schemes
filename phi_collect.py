#!/usr/bin/env python3
"""Collect plus-mode schemes for phi_k (or any search2 target) and rank them.
theta_fwd: largest x with  sum_{j>d} |p_j - c_j| x^j  <= u * f(x)   (forward relative truncation error,
using the scheme's own tail and the Taylor tail beyond the scheme's degree), u = 2^-53.
usage: phi_collect.py -m 5 -d 24 --func phi1 --trials 60 --out sols/phi1_m5d24.json
"""
import argparse, json, math, time
import numpy as np
import mpmath as mp
from search2 import Scheme, lm, target, logcoeff
from stabopt import majorant_proxy

mp.mp.dps = 50
U = mp.mpf(2) ** -53


def exact_coef(j, func):
    if func == 'exp': return 1 / mp.factorial(j)
    if func.startswith('phi'): return 1 / mp.factorial(j + int(func[3:]))
    if func == 'cosB': return (-1) ** j / mp.factorial(2 * j)
    if func == 'sincB': return (-1) ** j / mp.factorial(2 * j + 1)
    raise ValueError(func)


def theta_fwd(p, d, func, K=160):
    c = [exact_coef(j, func) for j in range(K + 1)]
    err = lambda x: sum(abs((mp.mpf(p[j]) if j < len(p) else 0) - c[j]) * x ** j for j in range(d + 1, K + 1))
    f = lambda x: sum(abs(c[j]) * x ** j for j in range(K + 1))  # conservative for alternating series
    lo, hi = mp.mpf('1e-4'), mp.mpf(1)
    while err(hi) < U * f(hi): hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if err(mid) < U * f(mid): lo = mid
        else: hi = mid
    return float(lo)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('-m', type=int, required=True); ap.add_argument('-d', type=int, required=True)
    ap.add_argument('--func', required=True); ap.add_argument('--trials', type=int, default=50)
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--out', required=True)
    ap.add_argument('-s', type=float, default=None)
    a = ap.parse_args()
    ap2 = None
    s = a.s if a.s else max(1.0, a.d / 2.718)
    S = Scheme(a.m); t, w = target(a.m, a.d, s, a.func); rows = np.arange(a.d + 1)
    rng = np.random.default_rng(a.seed); sols = []; t0 = time.time()
    for tr in range(a.trials):
        th, f = lm(S, rng.normal(size=S.npar), t, w, rows, iters=2000)
        if f > 1e-24: continue
        out, _ = S.eval(th, False)
        p = [exact_coef(j, a.func) if j <= a.d else mp.mpf(out[j]) / mp.mpf(s) ** j for j in range(S.N)]
        thf = theta_fwd(p, a.d, a.func)
        prox = majorant_proxy(S, th, thf / s)
        sols.append({'theta': thf, 's': s, 'params': [float(x) for x in th], 'f': f, 'proxy': prox,
                     'maxpar': float(np.max(np.abs(th)))})
        print(f"[{time.time()-t0:.0f}s] trial {tr}: theta_fwd={thf:.4f} proxy={prox:.1f} maxpar={np.max(np.abs(th)):.1e}", flush=True)
        sols.sort(key=lambda z: -z['theta'])
        json.dump({'m': a.m, 'd': a.d, 'mode': 'plus', 'func': a.func, 'sols': sols}, open(a.out, 'w'))
