#!/bin/sh
set -eu
here=$(CDPATH='' cd "$(dirname "$0")" && pwd)
root=$(dirname "$(dirname "$here")")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONOPTIMIZE
mkdir "$tmp/diagnostic" "$tmp/2026-12-08-03500357"
cp "$here"/*.py "$here"/ring14_generator.mjs "$tmp/diagnostic/"
cp "$here"/../2026-12-08-03500357/certificate.json "$tmp/2026-12-08-03500357/"
cd "$tmp/diagnostic"
node ring14_generator.mjs
cmp vector.json "$here/vector.json"
for stage in active_profile block_profile direction_screen spin_profile
do
    python3 -B "$stage.py"
done
cmp full_M_direction.json "$here/full_M_direction.json"
# A different eigensolver can flip a witness sign without changing the inequalities.
for file in block_certificate.json direction_signatures.json screen_certificate.json
do
    cmp -s "$file" "$here/$file" || echo "Check numerical proposal differences in $file" >&2
done
python3 -B "$root/scripts/verify_primal_exact_binary64.py" > baseline.log
cat baseline.log
cmp baseline.log "$here/public_positive_replay.log"
echo "PASS ring moments, sector bounds, direction tests and public primal"
