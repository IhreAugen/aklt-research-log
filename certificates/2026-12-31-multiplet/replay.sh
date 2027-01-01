#!/bin/sh
# Exact replay only; no optimization, remote access or candidate regeneration.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for mode in standalone inertia compress cone cone-intervals boundary rank-ceiling target-sweep sweep-boundary fusion annihilator channel-price full-pure-dual pure-separation; do
  printf '\n=== independent multiplet %s ===\n' "$mode"
  python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection "--multiplet-$mode"
done
printf '\nPASS all independent multiplet/rank/cone/boundary checks\n'
