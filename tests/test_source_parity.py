"""Reproducible source-parity test for the metric adapter.

Run with pytest, or directly:

    python tests/test_source_parity.py

Needs the two pinned upstream checkouts and the dataset (see README_setup in the
reply file, or set MIC3_MMSIM_DIR, MIC3_FASTGYM_DIR and MIC3_DATA_DIR).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mic3 import metrics, parity, upstream  # noqa: E402

REL_TOL = 1e-9  # only the 12-sector sum is not bit-identical (floating-point summation order)


def test_upstream_files_match_pinned_revisions():
    upstream.verify("mmsim")
    upstream.verify("sem_fastgym")


def test_adapter_matches_direct_upstream_calls_on_real_frames():
    recs = parity.run_parity()
    assert len({(r["volume"], r["offset"]) for r in recs}) == 45
    bad = [r for r in recs if r["rel_diff"] > REL_TOL]
    assert not bad, f"{len(bad)} mismatches, first: {bad[0]}"
    exact = [r for r in recs if r["output"] != "sum_of_12_equals_polar_total"]
    assert all(r["identical"] for r in exact), "an adapter output is not bit-identical to the upstream call"


def test_family_membership_is_explicit():
    assert len(metrics.SIX) == 6 and len(metrics.FAMILIES) == 8
    assert len(metrics.FAMILIES["core4_sectors"]) == 12
    names = [n for fam in metrics.FAMILIES.values() for n in fam]
    assert len(names) == len(set(names)) == 19


def test_constant_images_are_reported_not_hidden():
    flat = {(r["input"], r["output"]): r for r in parity.flat_inputs()}
    # An all-zero frame: MMSim's max-normalisation divides by zero, so its outputs are undefined.
    for name in ("HFsum", "SC", "FRCsum"):
        assert not flat[("all_zero", name)]["finite"]
    # Upstream FRC reports its best possible resolution when the curve is undefined.
    assert flat[("all_zero", "FRCres")]["adapter_value"] == metrics.FRC_NO_CUTOFF
    assert math.isfinite(flat[("constant_128", "tenengrad")]["adapter_value"])


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL  {name}: {exc}")
    raise SystemExit(1 if failures else 0)
