#!/usr/bin/env python3
"""Fast LM search for m-product polynomial evaluation schemes matching exp Taylor coefficients.

Scheme: B0=1, B1=x, B2=x^2 (P1), P_k = (sum_j a_kj B_j)(sum_j b_kj B_j), k=2..m,
out = sum_j c_j B_j.  All parameters (a,b,c) optimized jointly with analytic Jacobian.
Residual rows: matched coefficients k<=d: (out_k - t_k)/t_k ; for mode exact, rows k>d:
out_k / w_k where w_k = s^k/k! (relative to the Taylor term that would be there).
"""
import math, json, argparse, sys, time
import numpy as np


def toeplitz_lower(v, N):
    T = np.zeros((N, N))
    for i in range(N):
        T[i:, i] = v[:N - i]
    return T


class Scheme:
    def __init__(self, m):
        self.m = m
        self.N = 2 ** m + 1
        self.layout = []  # (k, nb)
        p = 0
        for k in range(2, m + 1):
            nb = k + 1
            self.layout.append((p, nb))
            p += 2 * nb
        self.nprod = p
        self.nb_final = m + 2
        self.npar = p + self.nb_final

    def eval(self, th, jac=True):
        N, npar = self.N, self.npar
        B = np.zeros((self.m + 2, N))
        B[0, 0] = 1; B[1, 1] = 1; B[2, 2] = 1
        dB = np.zeros((self.m + 2, npar, N)) if jac else None
        for idx, (p, nb) in enumerate(self.layout):
            a = th[p:p + nb]; b = th[p + nb:p + 2 * nb]
            L = a @ B[:nb]; R = b @ B[:nb]
            k = 3 + idx
            B[k] = np.convolve(L, R)[:N]
            if jac:
                dL = np.tensordot(a, dB[:nb], axes=(0, 0))  # npar x N
                dR = np.tensordot(b, dB[:nb], axes=(0, 0))
                dL[p:p + nb] += B[:nb]
                dR[p + nb:p + 2 * nb] += B[:nb]
                TR = toeplitz_lower(R, N); TL = toeplitz_lower(L, N)
                dB[k] = dL @ TR.T + dR @ TL.T
        c = th[self.nprod:]
        out = c @ B
        if not jac:
            return out, None
        dout = np.tensordot(c, dB, axes=(0, 0))  # npar x N
        dout[self.nprod:] += B
        return out, dout.T  # N x npar


def lm(S, th, t, w, rows, iters=3000, tol=1e-28, lam=1e-3, verbose=False):
    def res(th, jac=True):
        out, J = S.eval(th, jac)
        r = (out[rows] - t[rows]) / w[rows]
        return r, (J[rows] / w[rows, None] if jac else None)
    r, J = res(th)
    f = r @ r
    for it in range(iters):
        g = J.T @ r
        A = J.T @ J
        dg = np.diag(A).copy() + 1e-12
        while True:
            try:
                delta = np.linalg.solve(A + lam * np.diag(dg), -g)
            except np.linalg.LinAlgError:
                lam *= 10; continue
            thn = th + delta
            rn, _ = res(thn, False)
            fn = rn @ rn
            if np.isfinite(fn) and fn < f:
                th, f = thn, fn
                r, J = res(th)
                lam = max(lam / 3, 1e-15)
                break
            lam *= 4
            if lam > 1e12:
                return th, f
        if f < tol:
            break
    return th, f


def logcoeff(k, func):
    """(sign, log|c_k|) of the Taylor coefficient of x^k (variable seen by the scheme)."""
    lg = math.lgamma
    if func == 'exp':
        return 1, -lg(k + 1)
    if func == 'cosB':   # cos(A) = sum (-1)^k B^k/(2k)!, B = A^2
        return (-1) ** k, -lg(2 * k + 1)
    if func == 'coshB':  # cosh(A) = sum B^k/(2k)!
        return 1, -lg(2 * k + 1)
    if func == 'sincB':  # sin(A)/A = sum (-1)^k B^k/(2k+1)!
        return (-1) ** k, -lg(2 * k + 2)
    if func.startswith('phi'):  # phi_k(x) = sum x^j/(j+k)!
        kk = int(func[3:])
        return 1, -lg(k + kk + 1)
    raise ValueError(func)


def coeff(k, func):
    sg, l = logcoeff(k, func)
    return sg * math.exp(l)


def target(m, d, s, func='exp'):
    N = 2 ** m + 1
    t = np.zeros(N); w = np.zeros(N)
    for k in range(N):
        sg, l = logcoeff(k, func)
        w[k] = math.exp(l + k * math.log(s))
        if k <= d:
            t[k] = sg * w[k]
    return t, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-m', type=int, required=True)
    ap.add_argument('-d', type=int, required=True)
    ap.add_argument('--mode', default='exact')
    ap.add_argument('-s', type=float, default=None)
    ap.add_argument('--trials', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--out', default=None)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--func', default='exp')
    a = ap.parse_args()
    s = a.s if a.s else max(1.0, a.d / 2.718)
    S = Scheme(a.m)
    t, w = target(a.m, a.d, s, a.func)
    rows = np.arange(S.N) if a.mode == 'exact' else np.arange(a.d + 1)
    rng = np.random.default_rng(a.seed)
    best = (np.inf, None)
    t0 = time.time()
    for tr in range(a.trials):
        th = rng.normal(size=S.npar) * a.scale
        th, f = lm(S, th, t, w, rows, iters=a.iters)
        if f < best[0]:
            best = (f, th)
            print(f"trial {tr} t={time.time()-t0:.0f}s: f={f:.3e}", flush=True)
        if f < 1e-26:
            break
    print("BEST", best[0])
    if a.out and best[1] is not None:
        json.dump({'m': a.m, 'd': a.d, 'mode': a.mode, 's': s, 'f': best[0], 'theta': list(best[1])}, open(a.out, 'w'))


if __name__ == '__main__':
    main()
