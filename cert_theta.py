import json, sys
import mpmath as mp
from theta import theta
mp.mp.dps = 60
for f in sys.argv[1:]:
    D = json.load(open(f))
    p = [mp.mpf(x) for x in D['poly']]
    d = D['d']
    p = [mp.mpf(1)/mp.factorial(k) if k <= d else p[k] for k in range(len(p))]
    th = theta(p)
    D['theta_bwd'] = float(th)
    json.dump(D, open(f, 'w'), indent=1)
    print(f, 'theta =', mp.nstr(th, 10), 'tail rel err', D['rel_err_vs_taylor'][d+1:d+4])
