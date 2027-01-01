#!/bin/sh
# Independent exact replays; no optimization or network.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for mode in rank-two-dual rank-two-nonaligned sector-primal group-primal cross-rank-two pair-cover ring-response triple-cover mass-bound energy-bound support-refine rank-three-core core-refine; do
  printf '\n=== independent multiplet %s ===\n' "$mode"
  python -B certificates/2026-12-29-exact-spin/exact_spin.py --reflection "--multiplet-$mode"
done
python -B certificates/2026-12-31-multiplet/pvbs_pure_control.py
printf '\nPASS all independent block 2 multiplet/support/weight checks\n'
