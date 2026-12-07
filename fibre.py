#!/usr/bin/env python3
"""Projected-gradient descent of the rounding proxy along the solution fibre (same polynomial
coefficients 0..d), with Gauss-Newton retraction.  Also tries random restarts of the plus-mode
search and keeps the best proxy.
usage: fibre.py sols.json theta out.json [steps]
"""
import sys, json, math
import numpy as np
import os
TOL = float(os.environ.get("FIBRE_TOL", "1e-12"))
from search2 import Scheme, target, lm
from stabopt import majorant_proxy


def run(S, th, t, w, rows, x, steps=3000):
    def F(th):
        out, J = S.eval(th, True)
        return (out[rows] - t[rows]) / w[rows], J[rows] / w[rows, None]

    def phi(th):
        return math.log(majorant_proxy(S, th, x))

    def grad(th, h=1e-6):
        g = np.zeros_like(th); f0 = phi(th)
        for i in range(len(th)):
            tp = th.copy(); tp[i] += h * max(1, abs(th[i]))
            g[i] = (phi(tp) - f0) / (tp[i] - th[i])
        return g

    lr = 1e-2
    cur = phi(th)
    for it in range(steps):
        r, J = F(th)
        g = grad(th)
        # project g onto null space of J
        Q, _ = np.linalg.qr(J.T)  # columns span row space of J
        gp = g - Q @ (Q.T @ g)
        cand = th - lr * gp / (np.linalg.norm(gp) + 1e-30) * np.linalg.norm(th)
        # retract
        for _ in range(20):
            rc, Jc = F(cand)
            if np.linalg.norm(rc) < 0.1 * TOL: break
            cand = cand - np.linalg.lstsq(Jc, rc, rcond=None)[0]
        rc, _ = F(cand)
        if np.linalg.norm(rc) < TOL and phi(cand) < cur:
            th, cur = cand, phi(cand); lr = min(lr * 1.5, 0.2)
        else:
            lr *= 0.5
            if lr < 1e-8: break
    return th, cur


if __name__ == '__main__':
    D = json.load(open(sys.argv[1])); theta = float(sys.argv[2]); outp = sys.argv[3]
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    m, d = D['m'], D['d']
    S = Scheme(m)
    res = []
    for i, sol in enumerate(D['sols']):
        if sol.get('theta', 0) < theta * 0.95: continue
        s = sol['s']; t, w = target(m, d, s, D.get('func', 'exp')); rows = np.arange(d + 1)
        x = theta / s
        th = np.array(sol['params'])
        p0 = majorant_proxy(S, th, x) / math.exp(theta)
        th, cur = run(S, th, t, w, rows, x, steps)
        p1 = math.exp(cur) / math.exp(theta)
        print(f"sol {i}: proxy {p0:.1f} -> {p1:.1f}", flush=True)
        res.append({'theta': theta, 's': s, 'params': list(th), 'proxy': p1, 'src': i})
        res.sort(key=lambda z: z['proxy'])
        json.dump({'m': m, 'd': d, 'mode': 'plus', 'sols': res}, open(outp, 'w'))
