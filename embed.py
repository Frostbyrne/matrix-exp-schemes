#!/usr/bin/env python3
"""Warm start for m+1 products from an m-product solution: copy products 2..m, add a small random
(m+1)-th product, keep the output combination (new output coefficient 0).  The embedded scheme
computes the same polynomial, so it satisfies the m-product matching equations exactly.
usage: embed.py in.json out.json [n_variants]
"""
import sys, json
import numpy as np
from search2 import Scheme

D = json.load(open(sys.argv[1])); out = sys.argv[2]
nv = int(sys.argv[3]) if len(sys.argv) > 3 else 8
m = D['m']; S0 = Scheme(m); S1 = Scheme(m + 1)
th0 = np.array([float(x) for x in D['params']]) if 'params' in D else np.array(D['sols'][0]['params'])
s = float(D['s']) if 's' in D else D['sols'][0]['s']
rng = np.random.default_rng(0)
sols = []
for v in range(nv):
    th = np.zeros(S1.npar)
    th[:S0.nprod] = th0[:S0.nprod]                      # products 2..m unchanged
    nb = m + 2                                          # last product sees B_0..B_{m+1}
    th[S0.nprod:S0.nprod + 2 * nb] = 1e-3 * rng.normal(size=2 * nb)
    c0 = th0[S0.nprod:]                                 # old output coefficients (m+2)
    th[S1.nprod:S1.nprod + len(c0)] = c0                # new output: same, last coef 0
    o0, _ = S0.eval(th0, False); o1, _ = S1.eval(th, False)
    assert np.allclose(o0, o1[:S0.N], rtol=1e-9, atol=1e-12), "embedding changed the polynomial"
    sols.append({'theta': 0.0, 's': s, 'params': [float(x) for x in th], 'f': 0.0})
json.dump({'m': m + 1, 'd': D['d'], 'mode': 'plus', 'sols': sols}, open(out, 'w'))
print(f"embedded m={m} d={D['d']} -> m={m+1}, {nv} variants, npar {S1.npar}")
