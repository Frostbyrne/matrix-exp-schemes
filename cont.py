#!/usr/bin/env python3
"""Degree continuation search: for each random start, solve plus-mode for d0, then d0+1, ...,
using the previous solution as the initial guess (with small perturbation), recording the highest
degree reached.  Saves every solution at the highest degree reached so far.
usage: cont.py -m 6 --d0 26 --dmax 35 --trials N --out file.json [--exact]
"""
import argparse, json, time, math
import numpy as np
import mpmath as mp
from search2 import Scheme, lm, target
from theta import theta

ap = argparse.ArgumentParser()
ap.add_argument('-m', type=int, required=True)
ap.add_argument('--d0', type=int, required=True)
ap.add_argument('--dmax', type=int, required=True)
ap.add_argument('--trials', type=int, default=100)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--iters', type=int, default=4000)
ap.add_argument('--mode', default='plus')
ap.add_argument('--out', required=True)
ap.add_argument('--ftol', type=float, default=1e-18)
ap.add_argument('--func', default='exp')
ap.add_argument('-s', type=float, default=None)
ap.add_argument('--minutes', type=float, default=1e9)
ap.add_argument('--init', default=None, help='resume: start every trial from the solutions in this json (perturbed after the first)')
a = ap.parse_args()
S = Scheme(a.m)
rng = np.random.default_rng(a.seed)
best_d = {}
store = {}
t0 = time.time()
INIT = None
if a.init:
    _D = json.load(open(a.init))
    INIT = [np.array(z['params']) for z in _D['sols']]
    a.d0 = _D['d'] + 1
    a.s = _D['sols'][0]['s']
for tr in range(a.trials):
    if time.time() - t0 > 60 * a.minutes:
        break
    if INIT is not None:
        th = INIT[tr % len(INIT)] + (0 if tr < len(INIT) else 1e-6 * rng.normal(size=S.npar))
    else:
        th = rng.normal(size=S.npar)
    d = a.d0
    reached = None
    if INIT is not None:
        reached = (d - 1, a.s, th.copy(), 0.0)  # resumed solution counts as reached (enables homotopy)
    while d <= a.dmax:
        if time.time() - t0 > 60 * a.minutes:
            break
        s = a.s if a.s else max(1.0, a.dmax / 2.718)  # fixed scaling keeps the continuation smooth
        t, w = target(a.m, d, s, a.func)
        rows = np.arange(S.N) if a.mode == 'exact' else np.arange(d + 1)
        # rescale parameters when s changes: scheme in y=x/s. Re-scaling x->x*s_old/s_new is
        # equivalent to scaling B1 by r; approximate by keeping params (LM fixes it).
        th1, f = lm(S, th.copy(), t, w, rows, iters=a.iters)
        if f > a.ftol and reached is not None and a.mode == 'plus':
            # homotopy on the new coefficient: move its target from the current value to Taylor
            out_cur, _ = S.eval(th, False)
            start = out_cur[d]; goal = t[d]
            thh = th.copy(); ok = True
            nsteps = 10
            lam = 0.0; step = 1.0 / nsteps
            while lam < 1.0 - 1e-12:
                lam_n = min(1.0, lam + step)
                tt = t.copy(); tt[d] = (1 - lam_n) * start + lam_n * goal
                cand, fc = lm(S, thh.copy(), tt, w, rows, iters=a.iters)
                if fc < a.ftol:
                    thh, lam = cand, lam_n; step = min(step * 1.5, 0.5)
                else:
                    step /= 2
                    if step < 1e-4:
                        ok = False; break
            if ok:
                th1, f = lm(S, thh, t, w, rows, iters=a.iters)
        if f > a.ftol:
            # retry with perturbation
            th1, f = lm(S, th + 1e-3 * rng.normal(size=S.npar), t, w, rows, iters=a.iters)
        if f > a.ftol:
            break
        reached = (d, s, th1.copy(), f)
        # checkpoint immediately (jobs may be killed by a hard timeout)
        if d >= max(store, default=-1):
            _ck = {'theta': float('nan'), 's': s, 'params': [float(x) for x in th1], 'f': f, 'rel_tail': []}
            _prev = store.get(d, [])
            json.dump({'m': a.m, 'd': d, 'mode': a.mode, 'sols': _prev + [_ck], 'partial': True}, open(a.out, 'w'))
        th = th1
        d += 1
    if reached is None:
        print(f"[{time.time()-t0:.0f}s] trial {tr}: failed at d0", flush=True)
        continue
    d, s, th1, f = reached
    out, _ = S.eval(th1, False)
    p = [mp.mpf(1) / mp.factorial(k) if k <= d else mp.mpf(out[k]) / mp.mpf(s) ** k for k in range(S.N)]
    thv = float(theta(p)) if a.func == 'exp' else float('nan')
    from search2 import coeff
    w_ = target(a.m, a.dmax, s, a.func)[1] * np.array([coeff(k, a.func) / abs(coeff(k, a.func)) if coeff(k, a.func) != 0 else 1 for k in range(S.N)])
    rel = out / w_ - 1
    print(f"[{time.time()-t0:.0f}s] trial {tr}: reached d={d} theta={thv:.4f} maxpar={np.max(np.abs(th1)):.2e} tail={rel[d+1:d+3]}", flush=True)
    store.setdefault(d, []).append({'theta': thv, 's': s, 'params': [float(x) for x in th1], 'f': f,
                                    'rel_tail': [float(x) for x in rel[d + 1:]]})
    dm = max(store)
    json.dump({'m': a.m, 'd': dm, 'mode': a.mode, 'sols': store[dm], 'reached_hist': {str(k): len(v) for k, v in store.items()}},
              open(a.out, 'w'))
