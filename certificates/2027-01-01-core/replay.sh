#!/bin/sh
# All exact arithmetic proof replay, no new optimization.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=certificates/2027-01-01-core
spin=certificates/2026-12-29-exact-spin/exact_spin.py
python -B "$d/krylov_defect.py"
python -B "$d/full_defect.py"
python -B "$d/defect_threshold.py"
python -B "$spin" --reflection --multiplet-krylov-profile
python -B "$spin" --reflection --multiplet-krylov-responses
python -B "$spin" --reflection --multiplet-sector-primal
python -B "$spin" --reflection --multiplet-range-exclusion
python -B "$spin" --reflection --multiplet-exclusive-certify
python -B "$spin" --reflection --multiplet-core-complete
python -B "$spin" --reflection --multiplet-four-complete
python -B "$spin" --reflection --multiplet-support-refine
python -B "$spin" --reflection --multiplet-mass-bound
python -B "$spin" --reflection --multiplet-cancellation-bound
python -B "$d/exclusive_control.py"
python -B "$spin" --reflection --multiplet-leaf-scan 2minus
python -B "$d/sewing_obstruction.py"
python -B "$d/projected_lift.py"
python -B "$d/ring_lift_control.py"
python -B "$d/ring_lift_minimum.py"
python -B "$d/support_cover.py"
python -B "$d/extreme_rank_budget.py"
printf '\nPASS January 1 combined exact proof replays\n'
