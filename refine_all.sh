#!/bin/bash
# refine+certify+stability for all sols in $1 with theta > $2 ; outputs cert/<base>_<idx>.json
f=$1; thr=$2; base=$(basename $f .json)
for idx in $(.venv/bin/python -c "
import json,sys
D=json.load(open('$f'))
print(' '.join(str(i) for i,s in enumerate(D['sols']) if s['theta']>$thr))"); do
  out=cert/${base}_$idx.json
  [ -f $out ] && continue
  nice -n 19 .venv/bin/python refine.py $f --idx $idx --dps 60 --out $out | grep -E "Krawczyk|cond" 
  nice -n 19 .venv/bin/python stability.py $out 2.5 12
done
