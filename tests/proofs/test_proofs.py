"""Verify Z3 SMT-LIB2 proofs for _sleef_expf and UNesT spatial geometry."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).parent
PROOF_FILES = ("sleef_expf.smt2", "unest_geometry.smt2")


@pytest.mark.parametrize("filename", PROOF_FILES)
def test_z3_proof_is_unsat(filename: str) -> None:
    """Every negated invariant in the SMT-LIB2 proof script returns unsat."""
    z3_bin = shutil.which("z3")
    if z3_bin is None:
        pytest.skip("z3 binary not installed on PATH")
    proof = PROOFS_DIR / filename
    proc = subprocess.run(
        [z3_bin, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    statuses = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert statuses, f"No Z3 check-sat output for {filename}"
    assert all(status == "unsat" for status in statuses), (
        f"Unexpected Z3 result for {filename}: {statuses!r}"
    )
