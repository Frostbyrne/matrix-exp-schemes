#!/usr/bin/env python3
"""Load-robust timing: single-threaded process CPU time, minimum over repeats.
Compares torch.linalg.matrix_exp with new_matrix_exp (24+ kernel) on batches of matrices whose
norms all exceed theta_18, at sizes where matrix products dominate."""
import time, math, sys
import numpy as np
import torch
from torch_bench import new_matrix_exp

torch.set_num_threads(1)
rng = np.random.default_rng(3)
reps = 7
for dt in [torch.float64, torch.float32]:
    for n, batch in [(64, 32), (256, 4), (512, 2)]:
        A = torch.tensor(rng.normal(size=(batch, n, n)), dtype=torch.float64)
        norms = torch.tensor(10 ** rng.uniform(math.log10(2), math.log10(100), size=batch), dtype=torch.float64)
        A = (A * (norms / torch.linalg.matrix_norm(A, ord=1))[:, None, None]).to(dt)
        res = {}
        for name, f in [('torch', torch.linalg.matrix_exp), ('new', new_matrix_exp)]:
            f(A)
            best = float('inf')
            for _ in range(reps):
                t0 = time.process_time(); f(A); best = min(best, time.process_time() - t0)
            res[name] = best
        print(f"{str(dt):14s} n={n:4d} batch={batch:3d}: torch {res['torch']*1e3:9.1f} ms  new {res['new']*1e3:9.1f} ms  speedup {res['torch']/res['new']:.3f}", flush=True)
