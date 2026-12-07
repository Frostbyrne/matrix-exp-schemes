#!/usr/bin/env python3
"""High-precision refinement and rigorous certification of an m-product scheme.

1. Gauss-Newton (min-norm) refinement of all parameters in mpmath to `dps` digits so that the
   scheme's coefficients 0..d equal 1/k! (unscaled variable; scaled params rescaled).
2. Certification: choose d+1 free parameters (column-pivoted QR), fix the rest at their (exactly
   representable) refined values, and run an interval Krawczyk test on the resulting square system.
   Success proves an exact real solution exists inside the reported box.
Output JSON with parameters as decimal strings.
"""
import sys, json, math, argparse
import numpy as np
import mpmath as mp
from mpmath import iv
from search2 import Scheme


def eval_poly(S, th, ctx):
    """Evaluate scheme coefficients (scaled variable) with generic number type ctx (mp or iv)."""
    N = S.N
    zero, one = ctx.mpf(0), ctx.mpf(1)
    B = [[zero] * N for _ in range(3)]
    B[0][0] = one; B[1][1] = one; B[2][2] = one
    for (p, nb) in S.layout:
        a = th[p:p + nb]; b = th[p + nb:p + 2 * nb]
        L = [sum((a[j] * B[j][i] for j in range(nb)), zero) for i in range(N)]
        R = [sum((b[j] * B[j][i] for j in range(nb)), zero) for i in range(N)]
        P = [zero] * N
        for i in range(N):
            if L[i] == 0: continue
            for k in range(N - i):
                P[i + k] += L[i] * R[k]
        B.append(P)
    c = th[S.nprod:]
    return [sum((c[j] * B[j][i] for j in range(len(B))), zero) for i in range(N)]


FUNC = 'exp'


def tcoef(k, ctx):
    """exact Taylor coefficient of x^k for FUNC, in context ctx (mp/iv)."""
    if FUNC == 'exp':
        return 1 / ctx.factorial(k)
    if FUNC == 'cosB':
        return (-1) ** k / ctx.factorial(2 * k)
    if FUNC == 'sincB':
        return (-1) ** k / ctx.factorial(2 * k + 1)
    if FUNC.startswith('phi'):
        return 1 / ctx.factorial(k + int(FUNC[3:]))
    raise ValueError(FUNC)


def residual(S, th, d, s, ctx):
    out = eval_poly(S, th, ctx)
    # scaled target t_k = c_k s^k, relative residual
    return [(out[k] - tcoef(k, ctx) * s ** k) / (tcoef(k, ctx) * s ** k) for k in range(d + 1)]


def jac_mp(S, th, d, s):
    # forward differences are not rigorous but fine for Newton; use complex-step-free central diff in high precision
    h = mp.mpf(10) ** (-(mp.mp.dps // 2))
    r0 = residual(S, th, d, s, mp)
    J = mp.matrix(d + 1, len(th))
    for j in range(len(th)):
        tp = list(th); tp[j] += h
        tm = list(th); tm[j] -= h
        rp = residual(S, tp, d, s, mp); rm = residual(S, tm, d, s, mp)
        for i in range(d + 1):
            J[i, j] = (rp[i] - rm[i]) / (2 * h)
    return r0, J


def refine(S, th, d, s, steps=30, zeros=()):
    th = [mp.mpf(x) for x in th]
    for j in zeros: th[j] = mp.mpf(0)
    for it in range(steps):
        r, J = jac_mp(S, th, d, s)
        for j in zeros:
            for i in range(d + 1): J[i, j] = 0
        nr = mp.sqrt(sum(x * x for x in r))
        print(f"  newton {it}: |r| = {mp.nstr(nr, 5)}", flush=True)
        if nr < mp.mpf(10) ** (-(mp.mp.dps - 8)):
            break
        JJt = J * J.T
        y = mp.lu_solve(JJt, mp.matrix(r))
        dx = J.T * y
        th = [th[j] - dx[j] for j in range(len(th))]
    return th, nr


def choose_free(S, th, d, s, zeros=()):
    _, J = jac_mp(S, th, d, s)
    Jn = np.array(J.tolist(), dtype=float)
    Jn[:, list(zeros)] = 0.0
    import scipy.linalg
    _, _, piv = scipy.linalg.qr(Jn, pivoting=True)
    free = sorted(piv[:d + 1].tolist())
    cond = np.linalg.cond(Jn[:, free])
    return free, cond


def krawczyk(S, th, free, d, s, rad):
    """Interval Krawczyk test around th (mp values) for the square system in the free variables."""
    iv.dps = mp.mp.dps
    n = len(free)
    # midpoint jacobian & inverse (mp, non-rigorous is fine for Y)
    _, J = jac_mp(S, th, d, s)
    Jf = mp.matrix(n, n)
    for i in range(n):
        for k, j in enumerate(free):
            Jf[i, k] = J[i, j]
    Y = mp.inverse(Jf)
    # interval box
    X = [iv.mpf([th[j] - rad, th[j] + rad]) if j in free else iv.mpf(th[j]) for j in range(len(th))]
    xm = [iv.mpf(th[j]) for j in range(len(th))]
    s_iv = iv.mpf(s)
    Fm = residual(S, xm, d, s_iv, iv)
    # interval jacobian over box via forward-mode would be best; use mean-value form by
    # interval central differences is not rigorous. Instead compute Jacobian enclosure with
    # automatic differentiation over intervals (dual numbers).
    JX = jac_interval(S, X, free, d, s_iv)
    n_ = n
    K = []
    for i in range(n_):
        acc = iv.mpf(th[free[i]])
        # - Y F(xm)
        acc -= sum((iv.mpf(Y[i, k]) * Fm[k] for k in range(n_)), iv.mpf(0))
        # + (I - Y J(X)) (X - xm)
        for k in range(n_):
            m_ik = (iv.mpf(1) if i == k else iv.mpf(0)) - sum((iv.mpf(Y[i, l]) * JX[l][k] for l in range(n_)), iv.mpf(0))
            acc += m_ik * (X[free[k]] - xm[free[k]])
        K.append(acc)
    ok = all((K[i].a > X[free[i]].a) and (K[i].b < X[free[i]].b) for i in range(n_))
    width = max(float(K[i].delta) for i in range(n_))
    return ok, width


class Dual:
    """Forward-mode AD with a vector of interval derivatives."""
    __slots__ = ('v', 'g')
    def __init__(self, v, g): self.v = v; self.g = g
    def __add__(s, o):
        if isinstance(o, Dual): return Dual(s.v + o.v, [a + b for a, b in zip(s.g, o.g)])
        return Dual(s.v + o, s.g)
    __radd__ = __add__
    def __sub__(s, o):
        if isinstance(o, Dual): return Dual(s.v - o.v, [a - b for a, b in zip(s.g, o.g)])
        return Dual(s.v - o, s.g)
    def __mul__(s, o):
        if isinstance(o, Dual): return Dual(s.v * o.v, [s.v * b + o.v * a for a, b in zip(s.g, o.g)])
        return Dual(s.v * o, [a * o for a in s.g])
    __rmul__ = __mul__
    def __truediv__(s, o):  # o scalar
        return Dual(s.v / o, [a / o for a in s.g])
    def __eq__(s, o): return False
    def __ne__(s, o): return True


class DualCtx:
    def __init__(self, n): self.n = n
    def mpf(self, x): return Dual(iv.mpf(x), [iv.mpf(0)] * self.n)
    def factorial(self, k): return iv.factorial(k)


def jac_interval(S, X, free, d, s_iv):
    n = len(free)
    ctx = DualCtx(n)
    th = []
    for j, x in enumerate(X):
        g = [iv.mpf(0)] * n
        if j in free:
            g[free.index(j)] = iv.mpf(1)
        th.append(Dual(x, g))
    out = eval_poly(S, th, ctx)
    J = []
    for k in range(d + 1):
        tk = tcoef(k, iv) * s_iv ** k
        J.append([gk / tk for gk in out[k].g])
    return J


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('solfile'); ap.add_argument('--idx', type=int, default=-1)
    ap.add_argument('--dps', type=int, default=80)
    ap.add_argument('--out', required=True)
    ap.add_argument('--func', default='exp')
    a = ap.parse_args()
    mp.mp.dps = a.dps
    D = json.load(open(a.solfile))
    FUNC = a.func if a.func != 'exp' else D.get('func', 'exp')
    m, d = D['m'], D['d']
    sols = D['sols'] if 'sols' in D else [D]
    sol = max(sols, key=lambda z: z.get('theta', 0)) if a.idx < 0 else sols[a.idx]
    S = Scheme(m)
    s = mp.mpf(sol['s'])
    print(f"m={m} d={d} theta(est)={sol.get('theta')}")
    zeros = D.get('zeros', [])
    th, nr = refine(S, sol['params'], d, s, zeros=zeros)
    free, cond = choose_free(S, th, d, s, zeros=zeros)
    assert not set(free) & set(zeros)
    print(f"free params {free}, cond {cond:.3e}")
    # round fixed params to short decimals? keep as is (exact mpf binary values)
    ok, width = False, None
    for rad in [mp.mpf(10) ** (-e) for e in (a.dps // 2, a.dps // 3, 2 * a.dps // 3)]:
        ok, width = krawczyk(S, th, free, d, s, rad)
        print(f"Krawczyk rad=1e-{int(-mp.log10(rad))}: {'PROVED' if ok else 'failed'} width={width:.2e}")
        if ok: break
    out = eval_poly(S, th, mp)
    poly = [out[k] / s ** k for k in range(S.N)]
    json.dump({'m': m, 'd': d, 's': mp.nstr(s, a.dps), 'dps': a.dps, 'certified': ok, 'free': free, 'zeros': zeros,
               'params': [mp.nstr(x, a.dps) for x in th],
               'poly': [mp.nstr(x, 40) for x in poly],
               'func': FUNC, 'rel_err_vs_taylor': [mp.nstr(poly[k] / tcoef(k, mp) - 1, 6) for k in range(S.N)]},
              open(a.out, 'w'), indent=1)
    print("saved", a.out)
    print("RESULT:", "PROVED" if ok else "NOT PROVED")
    sys.exit(0 if ok else 1)
