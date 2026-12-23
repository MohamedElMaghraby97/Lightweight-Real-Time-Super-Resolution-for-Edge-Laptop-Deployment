#!/bin/bash
# M2 screening runs, priority order. Re-running skips finished runs (train.py resumes from last.pt).
set -e
run() { echo "=== $1"; .venv/Scripts/python src/train.py --name "$@" --steps 20000 --val-every 2000 --log-every 1000 2>&1 | grep -v Warning | tail -1; }
run p0_x2_s0 --scale 2 --plain --seed 0
run p1_x2_s0 --scale 2 --seed 0
run p2_x2_l001 --scale 2 --lam 0.01 --seed 0
run p2_x2_l005 --scale 2 --lam 0.05 --seed 0
run p0_x2_s1 --scale 2 --plain --seed 1
run p1_x2_s1 --scale 2 --seed 1
run p0_x2_s2 --scale 2 --plain --seed 2
run p1_x2_s2 --scale 2 --seed 2
run p0_x4_s0 --scale 4 --plain --seed 0
run p1_x4_s0 --scale 4 --seed 0
echo ALL DONE
