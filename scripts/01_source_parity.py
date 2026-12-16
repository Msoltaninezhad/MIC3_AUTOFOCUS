"""Task 01, step 1: source-parity test of the metric adapter against the pinned upstream code.

    python scripts/01_source_parity.py

Writes results/01_metric_audit/parity.csv and flat_inputs.csv. Exits non-zero if any
compared quantity differs from the direct upstream call.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mic3 import data, parity, upstream  # noqa: E402


def write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    print(upstream.describe())
    recs = parity.run_parity()
    write(recs, data.RESULTS / "parity.csv")
    frames = sorted({(r["volume"], r["offset"]) for r in recs})
    print(f"\n{len(frames)} real frames, {len(recs)} compared quantities")
    by_check: dict[str, list[dict]] = {}
    for r in recs:
        by_check.setdefault(r["check"], []).append(r)
    failed = 0
    print(f"{'check':28s} {'n':>5s} {'identical':>9s} {'max_abs_diff':>13s} {'max_rel_diff':>13s}")
    for check, rs in by_check.items():
        ident = sum(r["identical"] for r in rs)
        tol_ok = all(r["rel_diff"] <= 1e-9 for r in rs)
        failed += 0 if tol_ok else 1
        print(f"{check:28s} {len(rs):5d} {ident:9d} {max(r['abs_diff'] for r in rs):13.3e} "
              f"{max(r['rel_diff'] for r in rs):13.3e}{'' if tol_ok else '   <-- MISMATCH'}")

    flat = parity.flat_inputs()
    write(flat, data.RESULTS / "flat_inputs.csv")
    print("\nConstant-image inputs (adapter):")
    for label in ("all_zero", "constant_128", "constant_255"):
        rows = [r for r in flat if r["input"] == label and not r["output"].startswith("__")]
        bad = [r["output"] for r in rows if not r["finite"]]
        exc = next(r["adapter_value"] for r in flat if r["input"] == label and r["output"] == "__adapter_exceptions__")
        print(f"  {label:13s} non-finite outputs: {bad if bad else 'none'}")
        print(f"  {'':13s} exceptions: {exc if exc else 'none'}")
        print(f"  {'':13s} direct upstream: "
              f"{next(r['adapter_value'] for r in flat if r['input'] == label and r['output'] == '__direct_upstream__')}")
    print("\nPARITY", "FAILED" if failed else "PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
