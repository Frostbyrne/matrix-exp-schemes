#!/usr/bin/env bash
# Independent checks of every published scheme. Run from a clean clone:
#   python3 -m venv .v && .v/bin/pip install -r requirements-verify.txt && PY=.v/bin/python ./verify_all.sh
# 1) verify.py: exact rational arithmetic (stdlib only) -- expands the published decimal coefficients and
#    prints max |p_k/c_k - 1| over the claimed coefficients; fails unless < 1e-40.
# 2) refine.py: interval Krawczyk test -- proves an exact real solution exists next to the published values.
set -euo pipefail
PY=${PY:-python3}
CERTS="m5d24_sparse m5d24_best m6d35 m7d44 phi1_m5d24 phi2_m5d24 phi3_m5d24 cos_m4d15 sin_m4d15 cos_m5d21 m6d32 m7d42 m7d40"
echo "== 1/2 exact-rational check (verify.py)"
python3 verify.py $(for c in $CERTS; do echo cert/$c.json; done)
echo "== 2/2 interval Krawczyk existence proofs (refine.py)"
tmp=$(mktemp -d)
for c in $CERTS; do
  printf '%-14s ' "$c"; OMP_NUM_THREADS=1 $PY refine.py cert/$c.json --dps 80 --out "$tmp/$c.json" | grep RESULT
done
echo "ALL CHECKS PASSED"
