#!/bin/bash
# usage: bg.sh name args...   -> runs collect.py niced in background, pid in sols/name.pid
name=$1; shift
cd ~/expmpoly
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nohup nice -n 19 .venv/bin/python collect.py "$@" --out sols/$name.json > sols/$name.log 2>&1 &
echo $! > sols/$name.pid
