#!/usr/bin/env python3
"""Drop-in comparison against torch.linalg.matrix_exp (PyTorch's Bader-Blanes-Casas T18 path).

new_matrix_exp: same scaling-and-squaring structure as PyTorch, but uses the certified 5-product
24+ kernel (theta = 2.5534 for float64, 5.3225 for float32) for norms above PyTorch's T12 range.
Reports: wall time (batched), matmul count, and accuracy vs a float64/mpmath reference.
"""
import json, math, time, sys
import numpy as np
import torch
import mpmath as mp

torch.set_num_threads(1)
D = json.load(open('cert/m5d24_best.json'))
S_ = float(D['s']); TH = [float(x) for x in D['params']]
LAYOUT = []
p = 0
for k in range(2, 6):
    nb = k + 1; LAYOUT.append((p, nb)); p += 2 * nb
NPROD = p
THETA = {torch.float64: 2.5534, torch.float32: 5.3225}
THETA18 = {torch.float64: 1.090863719290036, torch.float32: 3.010066362817634}


def kernel24(A):
    Y = A / S_
    I = torch.eye(A.shape[-1], dtype=A.dtype).expand_as(A)
    B = [I, Y, Y @ Y]
    for (p, nb) in LAYOUT:
        a = TH[p:p + nb]; b = TH[p + nb:p + 2 * nb]
        L = sum(a[j] * B[j] for j in range(nb)); R = sum(b[j] * B[j] for j in range(nb))
        B.append(L @ R)
    c = TH[NPROD:]
    return sum(c[j] * B[j] for j in range(len(B)))


def new_matrix_exp(A):
    """Batched; per-matrix scaling like PyTorch (uses max squarings over batch for simplicity)."""
    th = THETA[A.dtype]
    nrm = torch.linalg.matrix_norm(A, ord=1)
    s = torch.clamp(torch.ceil(torch.log2(nrm / th)), min=0)
    X = kernel24(A * torch.pow(2.0, -s).to(A.dtype)[..., None, None])
    # square only the matrices that need it (as PyTorch does)
    si = s.long()
    for i in range(int(si.max().item())):
        idx = (si > i).nonzero().squeeze(-1)
        Xi = X.index_select(0, idx)
        X = X.index_copy(0, idx, Xi @ Xi)
    return X


def matmuls_torch(nrm, dt):
    th = THETA18[dt]
    return 5 + max(0, math.ceil(math.log2(nrm / th))) if nrm > th else None


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    sizes = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [16, 128]
    for dt in [torch.float64, torch.float32]:
        for n in sizes:
            batch = max(4, min(64, 2 ** 22 // n ** 2))
            A = torch.tensor(rng.normal(size=(batch, n, n)), dtype=torch.float64)
            norms = torch.tensor(10 ** rng.uniform(math.log10(1.2), math.log10(200), size=batch), dtype=torch.float64)
            A = A * (norms / torch.linalg.matrix_norm(A, ord=1))[:, None, None]
            Ad = A.to(dt)
            # timing
            for f, name in [(torch.linalg.matrix_exp, 'torch'), (new_matrix_exp, 'new')]:
                f(Ad)
                t0 = time.perf_counter()
                for _ in range(5): f(Ad)
                t = (time.perf_counter() - t0) / 5
                print(f"{str(dt):14s} n={n:4d} {name:6s} time {t*1e3:8.2f} ms")
            # accuracy vs reference (float64 reference for float32; mpmath for float64 small n)
            if dt == torch.float32:
                ref = torch.linalg.matrix_exp(A).numpy()
            elif n <= 16:
                mp.mp.dps = 40
                ref = np.array([np.array(mp.expm(mp.matrix(A[i].numpy().tolist())).tolist(), dtype=float) for i in range(16)])
            else:
                continue
            k = ref.shape[0]
            u = 2.0 ** -53 if dt == torch.float64 else 2.0 ** -24
            for f, name in [(torch.linalg.matrix_exp, 'torch'), (new_matrix_exp, 'new')]:
                X = f(Ad[:k]).double().numpy()
                err = [np.linalg.norm(X[i] - ref[i], 1) / np.linalg.norm(ref[i], 1) / u for i in range(k)]
                print(f"{str(dt):14s} n={n:4d} {name:6s} err/u median {np.median(err):7.2f} max {np.max(err):8.2f}")
