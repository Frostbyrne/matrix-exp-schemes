#!/usr/bin/env python3
"""Independent verifier (pure Python, exact rational arithmetic, no dependencies).

Reads a scheme file (cert/*.json), converts every published decimal parameter to an exact rational,
evaluates the scheme symbolically as a polynomial in x with exact Fraction arithmetic, counts the
matrix products, and reports max_k<=d |p_k * k! - 1|.

Scheme semantics (m products):
  Y = A / s
  B0 = I, B1 = Y, B2 = Y*Y                                   (product 1)
  for k = 2..m:  B_{k+1} = (sum_j a_kj B_j) * (sum_j b_kj B_j)  over j = 0..k   (product k)
  result = sum_j c_j B_j                                      (no product)
usage: python3 verify.py cert/m5d24_best.json
"""
import json, sys
from fractions import Fraction
from math import factorial


def polymul(p, q, N):
    r = [Fraction(0)] * N
    for i, a in enumerate(p):
        if a == 0: continue
        for j, b in enumerate(q[:N - i]):
            if b: r[i + j] += a * b
    return r


def verify(path):
    D = json.load(open(path))
    m, d = D['m'], D['d']
    s = Fraction(D['s'])
    th = [Fraction(x) for x in D['params']]
    N = 2 ** m + 1
    # polynomials in x (the original variable); Y = x/s
    one = [Fraction(0)] * N; one[0] = Fraction(1)
    Y = [Fraction(0)] * N; Y[1] = 1 / s
    B = [one, Y, polymul(Y, Y, N)]
    products = 1
    p = 0
    for k in range(2, m + 1):
        nb = k + 1
        a, b = th[p:p + nb], th[p + nb:p + 2 * nb]; p += 2 * nb
        L = [sum(a[j] * B[j][i] for j in range(nb)) for i in range(N)]
        R = [sum(b[j] * B[j][i] for j in range(nb)) for i in range(N)]
        B.append(polymul(L, R, N)); products += 1
    c = th[p:]
    assert len(c) == len(B), "parameter count mismatch"
    out = [sum(c[j] * B[j][i] for j in range(len(B))) for i in range(N)]
    func = D.get('func', 'exp')
    if func == 'exp':
        coef = lambda k: Fraction(1, factorial(k))
    elif func == 'cosB':
        coef = lambda k: Fraction((-1) ** k, factorial(2 * k))
    elif func == 'sincB':
        coef = lambda k: Fraction((-1) ** k, factorial(2 * k + 1))
    elif func.startswith('phi'):
        kk = int(func[3:]); coef = lambda k: Fraction(1, factorial(k + kk))
    else:
        raise ValueError(func)
    errs = [abs(out[k] / coef(k) - 1) for k in range(d + 1)]
    worst = max(errs)
    tail = [float(out[k] / coef(k) - 1) for k in range(d + 1, min(d + 4, N))]
    extra = " (in B = A^2; +1 product for B, so " + str(products + 1) + " in total)" if func == "cosB" else (" (in B = A^2; sin(A) = A*S(B): +2 products, so " + str(products + 2) + " in total)" if func == "sincB" else "")
    print(f"{path} [{func}]: {products} matrix products{extra}, degree {N - 1}; "
          f"max_(k<={d}) |p_k / c_k - 1| = {float(worst):.3e}; next rel. coeff errors {['%.4f' % t for t in tail]}")
    return products, worst


if __name__ == '__main__':
    ok = True
    for f in sys.argv[1:]:
        prods, worst = verify(f)
        ok &= worst < Fraction(1, 10 ** 40)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
