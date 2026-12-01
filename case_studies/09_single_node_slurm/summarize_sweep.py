"""Timing and resume record of one case study 09 sweep.

Reads a sweep directory written by ``slurm/run_sweep.sh`` (driver events,
each seed's events and result) and SLURM's job completion log, and writes one
JSON record with:

* per array task and attempt: submit, start and end time from SLURM, the
  queue wait (start minus submit) and run time (end minus start), and the
  final state;
* per kill test: when the kill was issued, how many resamples the checkpoint
  held, when the resumed task started and from which resample it continued;
* per seed: whether every per-resample AP equals that of the uninterrupted
  reference run, bit for bit.

The completion log names the user, group and working directory. The record
keeps only the fields it needs, so none of those enter the repository.

Usage::

    python summarize_sweep.py <sweep-dir> <jobcomp.log> <reference-dir> --out timing.json
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

KEEP = ("JobId", "JobState", "SubmitTime", "StartTime", "EndTime", "NodeList", "ProcCnt",
        "ExitCode", "ArrayJobId", "ArrayTaskId", "Name")


def parse_jobcomp(path: Path) -> list[dict[str, str]]:
    """Rows of a jobcomp/filetxt log, keeping only the scheduling fields in KEEP."""
    rows = []
    for line in path.read_text().splitlines():
        fields = dict(m.groups() for m in re.finditer(r"(\w+)=(\S*)", line))
        rows.append({k: fields[k] for k in KEEP if k in fields})
    return rows


def _t(stamp: str) -> datetime:
    """SLURM local timestamp (no zone) or ISO UTC timestamp, as an aware datetime."""
    dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.astimezone()


def summarise(sweep: Path, jobcomp: Path, reference: Path) -> dict[str, Any]:
    """Build the timing and resume record for ``sweep``."""
    driver = [json.loads(x) for x in (sweep / "driver.jsonl").read_text().splitlines()]
    arrays = {d["array_job"] for d in driver if "array_job" in d}
    jobs = [r for r in parse_jobcomp(jobcomp)
            if r.get("Name") == "b2f-bootstrap" and int(r.get("ArrayJobId", -1)) in arrays]
    attempts = []
    for r in jobs:
        sub, start, end = (_t(r[k]) for k in ("SubmitTime", "StartTime", "EndTime"))
        attempts.append({**r, "queue_wait_s": (start - sub).total_seconds(),
                         "run_s": (end - start).total_seconds()})
    seeds: dict[str, Any] = {}
    for result in sorted(sweep.glob("seed_?.json")):
        seed = result.stem.split("_")[1]
        mine = json.loads(result.read_text())
        ref = json.loads((reference / result.name).read_text())
        events = [json.loads(x) for x in (sweep / f"seed_{seed}.events.jsonl").read_text().splitlines()]
        seeds[seed] = {
            "resamples": len(mine["ap"]),
            "identical_to_uninterrupted_reference": mine["ap"] == ref["ap"]
            and mine["inputs_sha256"] == ref["inputs_sha256"],
            "events": [{k: e[k] for k in ("event", "utc", "done", "slurm_job_id", "slurm_restart_count")}
                       for e in events]}
    kills = []
    for d in driver:
        if d["event"] not in ("requeue_task2", "kill9_task5"):
            continue
        seed = "2" if d["event"] == "requeue_task2" else "5"
        resume = next(e for e in seeds[seed]["events"] if e["event"] == "resume")
        kills.append({"test": d["event"], "seed": int(seed), "issued_utc": d["utc"],
                      "checkpointed_at_kill": d["checkpointed"], "resumed_from": resume["done"],
                      "resumed_utc": resume["utc"],
                      "kill_to_resumed_start_s": (_t(resume["utc"]) - _t(d["utc"])).total_seconds()})
    return {"schema": "slurm-sweep-timing-1", "scheduler": "single-node SLURM 25.11.9, user space",
            "machine": "rtx-5090-workstation", "driver": driver, "attempts": attempts,
            "kill_tests": kills, "seeds": seeds,
            "all_identical": all(s["identical_to_uninterrupted_reference"] for s in seeds.values()),
            "written_utc": datetime.now(timezone.utc).isoformat()}


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("sweep", type=Path)
    p.add_argument("jobcomp", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    rec = summarise(a.sweep, a.jobcomp, a.reference)
    a.out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for at in rec["attempts"]:
        print(f"task {at['ArrayJobId']}_{at['ArrayTaskId']} {at['JobState']:10s} "
              f"queue {at['queue_wait_s']:5.0f} s  run {at['run_s']:6.0f} s")
    for k in rec["kill_tests"]:
        print(f"{k['test']}: checkpoint {k['checkpointed_at_kill']}, resumed from {k['resumed_from']} "
              f"after {k['kill_to_resumed_start_s']:.1f} s")
    print("all seeds identical to reference:", rec["all_identical"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
