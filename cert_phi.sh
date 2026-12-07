#!/bin/bash
cd ~/expmpoly
for k in 1 2 3; do
  OMP_NUM_THREADS=1 nice -n 19 .venv/bin/python refine.py sols/phi${k}_m5d24.json --idx 0 --dps 60 --func phi$k --out cert/phi${k}_m5d24.json | grep -E "Krawczyk|cond" | tail -1
  python3 verify.py cert/phi${k}_m5d24.json
done
