"""Replay the archived witnesses and check that all third coordinates occur once."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "certificates/2026-12-25-affine-obstruction"


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    cert = json.loads((ROOT / "certificates/2026-12-08-03500357/certificate.json").read_text())
    ref = DATA / "prior/reference"
    for path in ("certificate.json", "certificates/2026-12-08-03500357/certificate.json"):
        assert cert == json.loads((ref / path).read_text())
    for path in ("data/z7.json.gz", "certificates/2026-12-08-03500357/factor.npz"):
        assert (ROOT / path).read_bytes() == (ref / path).read_bytes()
    words = cert["basis_words"]
    assert len(words) == 34 and words[:2] == [[0], [1]]
    target = Fraction("0.350036")
    caps = {}
    for stage, expected in (("direction_holdout", 0), ("two_plane", 0),
                            ("word_screen", 27), ("remaining_screen", 5), ("anchor_plane", 1)):
        data = json.loads((DATA / (stage + ".json")).read_text())
        assert Fraction(data["target"]) == target
        assert Fraction(data["baseline"]) == Fraction(cert["delta"]) == Fraction("0.3500357")
        if not expected:
            continue
        assert data["words"] == words
        cases = [c for c in data["cases"] if c["result"] == "exact excluded"]
        assert len(cases) == expected
        for case in cases:
            k = case["k"]
            assert k not in caps and (k == 34) == (stage == "anchor_plane")
            caps[k] = Fraction(case["cap"])
            assert caps[k] < target and Fraction(case["negative_residual"]) < 0
    assert sorted(caps) == list(range(2, 35))
    assert words[max(caps, key=caps.get)] == [0, 3]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    for script, log in (("replay_exact.py", "replay_exact.log"),
                        ("prior/reference/scripts/verify_primal_exact_binary64.py",
                         "public_positive_replay_today.log")):
        output = subprocess.check_output([sys.executable, "-I", DATA / script], cwd=DATA, env=env)
        print(output.decode().strip())
        assert output == (DATA / log).read_bytes(), log
    with TemporaryDirectory() as tmp:
        generator = shutil.copy(DATA / "prior/ring14_generator.mjs", tmp)
        output = subprocess.check_output(["node", generator], cwd=tmp)
        for value in (210074218513656, 441311862167932, 120559768, 99999989206224):
            assert str(value).encode() in output
        assert (Path(tmp) / "vector.json").read_bytes() == (DATA / "prior/vector.json").read_bytes()
    print("PASS 1 line + 1 plane + 33 distinct extensions, public primal and ring witness")


if __name__ == "__main__":
    main()
