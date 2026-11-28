"""Combine finished bootstrap seeds into confidence intervals per variant.

Reads every ``seed_<s>.json`` in a directory, pools the resamples, and writes
``summary.json``: per variant the full-subset AP, the 2.5 and 97.5 percentiles
of the pooled bootstrap AP, and per variant the paired difference to a
reference variant (default ``bench-5090_cuda_fp32``) with its percentile
interval and the share of resamples where the difference is below zero.

Usage::

    python aggregate.py runs/sweep --out runs/sweep/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import bootstrap_ap  # noqa: E402


def summarise(run_dir: Path, reference: str = "bench-5090_cuda_fp32") -> dict[str, Any]:
    """Pool the seeds in ``run_dir`` and return the summary record."""
    seeds = sorted(run_dir.glob("seed_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    seeds = [p for p in seeds if not p.name.endswith(".checkpoint.json")]
    if not seeds:
        raise ValueError(f"no finished seeds in {run_dir}")
    records = [json.loads(p.read_text()) for p in seeds]
    hashes = {json.dumps(r["inputs_sha256"], sort_keys=True) for r in records}
    if len(hashes) != 1:
        raise ValueError("seeds were run on different inputs")
    variants = records[0]["variants"]
    rows = [row for r in records for row in r["ap"]]
    ap = {v: np.array([row[v] for row in rows], dtype=float) for v in variants}
    truth, preds, _ = bootstrap_ap.load_inputs(bootstrap_ap.DEFAULT_SUBSET)
    full = bootstrap_ap.score_resample(bootstrap_ap.Resampler(truth, preds),
                                       np.arange(len(truth["images"])))
    out: dict[str, Any] = {
        "seeds": [r["seed"] for r in records], "resamples_total": len(rows),
        "inputs_sha256": records[0]["inputs_sha256"], "reference": reference,
        "interval": "percentile 2.5 to 97.5 of pooled resamples", "variants": {}}
    for v in variants:
        diff = ap[v] - ap[reference]
        out["variants"][v] = {
            "ap_full_subset": full[v],
            "ap_ci": [float(np.percentile(ap[v], 2.5)), float(np.percentile(ap[v], 97.5))],
            "diff_to_reference_full": full[v] - full[reference],
            "diff_ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "share_diff_below_zero": float(np.mean(diff < 0)),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", default="bench-5090_cuda_fp32")
    a = p.parse_args(argv)
    summary = summarise(a.run_dir, a.reference)
    a.out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for v, s in summary["variants"].items():
        print(f"{v:28s} AP {s['ap_full_subset']:.4f} [{s['ap_ci'][0]:.4f}, {s['ap_ci'][1]:.4f}]  "
              f"diff {s['diff_to_reference_full']:+.4f} [{s['diff_ci'][0]:+.4f}, {s['diff_ci'][1]:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
