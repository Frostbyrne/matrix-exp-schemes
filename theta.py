#!/usr/bin/env python3
"""Backward-error threshold theta for a polynomial approximant p(x) of exp(x).

p(A) = exp(A + dA) with dA = h(A), h(x) = log(exp(-x) p(x)) = sum_k h_k x^k (k > d).
theta(u) = max{ x : sum_k |h_k| x^k <= u x }  (relative backward error <= u), u = 2^-53.
"""
import sys, json, math
import mpmath as mp
mp.mp.dps = 60

U = mp.mpf(2) ** -53


def h_series(p, K):
    """p: list of mp coefficients. return coefficients of log(exp(-x)p(x)) up to x^K."""
    # q = exp(-x) p(x)
    e = [(-1) ** k / mp.factorial(k) for k in range(K + 1)]
    q = [mp.mpf(0)] * (K + 1)
    for i, pi in enumerate(p):
        if i > K: break
        for j in range(K + 1 - i):
            q[i + j] += pi * e[j]
    # log q, q[0]=1 : l' = q'/q
    l = [mp.mpf(0)] * (K + 1)
    for n in range(1, K + 1):
        sacc = n * q[n]
        for k in range(1, n):
            sacc -= k * l[k] * q[n - k]
        l[n] = sacc / n / q[0]
    return l


def theta(p, K=200, u=U):
    h = h_series([c if isinstance(c, mp.mpf) else mp.mpf(c) for c in p], K)
    def g(x):
        return sum(abs(h[k]) * x ** k for k in range(1, K + 1)) / x - u
    lo, hi = mp.mpf('1e-6'), mp.mpf(1)
    while g(hi) < 0:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if g(mid) < 0: lo = mid
        else: hi = mid
    return lo


def taylor(d):
    return [mp.mpf(1) / mp.factorial(k) for k in range(d + 1)]


if __name__ == '__main__':
    for d in [8, 12, 18, 21, 22, 24, 30]:
        print(f"T_{d}: theta = {mp.nstr(theta(taylor(d)), 8)}")
