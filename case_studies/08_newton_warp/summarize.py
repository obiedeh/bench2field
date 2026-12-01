"""Collect case study 08 results from the run directory into small committed records.

The raw outputs (Isaac Lab benchmark bundles, TensorBoard logs, checkpoints,
per-run logs) stay on the run machine under ``--root``. This script reads them
and writes only the fields the README tables use, into ``runs/`` beside this
file: ``part1_throughput.json``, ``part1_time_to_reward.json``,
``part1_transfer.json``, ``part2_<machine>.json``, ``part3_<machine>.json`` and
``summary.csv``. Host names, home paths and checkpoint paths are never copied:
records carry machine labels only.

Time to reward (fixed in ``PLAN.md`` before any run): the threshold is 80
percent of the highest per-iteration mean episode reward that any of the three
training runs reaches; for each run, the first iteration whose mean reward is
at or above it, and the training wall time up to the end of that iteration
(sum of RSL-RL's collection and learning time per iteration).

Usage::

    python summarize.py --root /mnt/backup/newton_warp [--thor-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKENDS = ("newton_mjwarp", "ovphysx", "isaacsim_physx")
REFERENCE = {  # NVIDIA environment-performance-release.csv, 2026-10-12 rows, RTX PRO 6000 Blackwell Server Edition
    "newton_mjwarp": {"total_fps_mean": 318650.60, "total_fps_std": 102751.21, "total_fps_peak": 352210.00,
                      "collection_fps_mean": 455387.42, "vram_mean_gb": 5.41, "vram_peak_gb": 7.46, "gpu_util_mean_pct": 41.33},
    "ovphysx": {"total_fps_mean": 157655.60, "total_fps_std": 17322.40, "total_fps_peak": 165299.00,
                "collection_fps_mean": 183379.66, "vram_mean_gb": 11.11, "vram_peak_gb": 11.71, "gpu_util_mean_pct": 49.83},
    "isaacsim_physx": {"total_fps_mean": 164777.20, "total_fps_std": 20521.16, "total_fps_peak": 174990.00,
                       "collection_fps_mean": 194789.44, "vram_mean_gb": 14.74, "vram_peak_gb": 15.37, "gpu_util_mean_pct": 50.41},
}


def _bundle(d: str) -> dict | None:
    files = sorted(glob.glob(os.path.join(d, "benchmark_training_*.json")))
    files = [f for f in files if not f.endswith("_summary.json")]
    return json.load(open(files[-1])) if files else None


def _quiet(d: str) -> str | None:
    p = os.path.join(d, "gpu_quiet_check.txt")
    return open(p).read().splitlines()[0] if os.path.exists(p) else None


def _contaminated(d: str) -> list[str]:
    """Compute processes other than this study's own (the Isaac Sim 6.2 venv) seen during a step.

    Read from the 15 s samples the run chain writes; home directories are replaced by ``<home>``.
    """
    p = os.path.join(d, "gpu_samples.txt")
    if not os.path.exists(p):
        return []
    seen = set()
    home = os.path.expanduser("~")
    for line in open(p):
        parts = line.strip().split(" ", 1)
        if len(parts) < 2:
            continue
        for proc in filter(None, parts[1].split(";")):
            fields = [x.strip() for x in proc.split(",")]
            name = fields[1] if len(fields) > 1 else fields[0]
            if "/mnt/backup/isaacsim-6.2/" not in name:
                seen.add(name.replace(home, "<home>"))
    return sorted(seen)


def throughput(root: str) -> list[dict]:
    rows = []
    for b in BACKENDS:
        d = os.path.join(root, "part1", "throughput", b, "measured")
        bun = _bundle(d)
        if bun is None:
            rows.append({"backend": b, "status": "not established", "reference": REFERENCE[b]})
            continue
        rt, rs = bun["runtime"], bun["resources"]
        rows.append({
            "backend": b,
            "status": bun["run"]["status"],
            "num_envs": bun["run"]["num_envs"],
            "seed": bun["run"]["seed"],
            "iterations": rt["iterations_completed"],
            "total_fps": rt["total_fps"],
            "collection_fps": rt["collection_fps"],
            "vram_gb": rs["gpu_mem_gb"],
            "gpu_util_pct": rs["gpu_util_pct"],
            "gpu": bun["hardware"]["gpu_devices"][0]["name"],
            "versions": {k: bun["versions"].get(k) for k in ("isaaclab_release", "isaacsim", "newton", "warp", "mjwarp", "ovphysx", "torch", "rsl_rl")},
            "physics_backend_reported": bun["run"]["config"]["physics_backend"],
            "gpu_quiet_check": _quiet(d),
            "other_gpu_processes_during_run": _contaminated(d),
            "reference": REFERENCE[b],
        })
    return rows


def time_to_reward(root: str) -> dict:
    runs = {}
    for b in BACKENDS:
        d = os.path.join(root, "part1", "train", b)
        bun = _bundle(d)
        tb = sorted(glob.glob(os.path.join(d, "logs", "rsl_rl", "lift_franka", "*", "events.out.tfevents.*")))
        if bun is None or not tb:
            runs[b] = {"status": "not established"}
            continue
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        ea = EventAccumulator(tb[-1], size_guidance={"scalars": 0})
        ea.Reload()
        rew = [e.value for e in ea.Scalars("Train/mean_reward")]
        coll = [e.value for e in ea.Scalars("Perf/collection_time")]
        learn = [e.value for e in ea.Scalars("Perf/learning_time")]
        cum, t = [], 0.0
        for c, lrn in zip(coll, learn):
            t += c + lrn
            cum.append(t)
        runs[b] = {
            "status": bun["run"]["status"],
            "iterations": len(rew),
            "reward": rew,
            "cum_train_s": cum,
            "final_reward": rew[-1] if rew else None,
            "max_reward": max(rew) if rew else None,
            "run_duration_s": bun["run"]["duration_s"],
            "success_rate_final": bun.get("success_rate"),
            "vram_gb": bun["resources"]["gpu_mem_gb"],
            "gpu_quiet_check": _quiet(d),
            "other_gpu_processes_during_run": _contaminated(d),
        }
    done = [r for r in runs.values() if r.get("max_reward") is not None]
    out = {"rule": "80 percent of the highest per-iteration mean episode reward any of the three runs reaches",
           "runs": {}}
    if len(done) == len(BACKENDS):
        best = max(r["max_reward"] for r in done)
        thr = 0.8 * best
        out["best_reward"], out["threshold"] = best, thr
        for b, r in runs.items():
            hit = next((i for i, v in enumerate(r["reward"]) if v >= thr), None)
            out["runs"][b] = {k: v for k, v in r.items() if k not in ("reward", "cum_train_s")}
            out["runs"][b]["threshold_iteration"] = hit
            out["runs"][b]["threshold_train_s"] = r["cum_train_s"][hit] if hit is not None else None
    else:
        out["status"] = "not established: not all three training runs finished"
        out["runs"] = {b: {k: v for k, v in r.items() if k not in ("reward", "cum_train_s")} for b, r in runs.items()}
    return out


def transfer(root: str) -> list[dict]:
    rows = []
    for t in BACKENDS:
        for p in BACKENDS:
            f = os.path.join(root, "part1", "transfer", f"{t}_on_{p}", "result.json")
            if os.path.exists(f):
                r = json.load(open(f))
                r.pop("checkpoint", None)
                rows.append({"trained_on": t, "played_on": p, **r, "gpu_quiet_check": _quiet(os.path.dirname(f))})
            else:
                rows.append({"trained_on": t, "played_on": p, "status": "not established"})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="/mnt/backup/newton_warp")
    ap.add_argument("--thor-dir", default=None, help="local copy of the Thor's out/ directory")
    args = ap.parse_args()
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)

    tp = throughput(args.root)
    (runs / "part1_throughput.json").write_text(json.dumps(tp, indent=2) + "\n")
    ttr = time_to_reward(args.root)
    (runs / "part1_time_to_reward.json").write_text(json.dumps(ttr, indent=2) + "\n")
    tr = transfer(args.root)
    (runs / "part1_transfer.json").write_text(json.dumps(tr, indent=2) + "\n")

    p2 = os.path.join(args.root, "part2", "rtx5090", "part2_rtx-5090-workstation.json")
    if os.path.exists(p2):
        (runs / "part2_rtx-5090-workstation.json").write_text(open(p2).read())
    p3 = {}
    for cfg in ("default_on", "fixed2_on", "fixed2_off"):
        f = os.path.join(args.root, "part3", "rtx5090", cfg, "result.json")
        p3[cfg] = json.load(open(f)) if os.path.exists(f) else {"status": "not established"}
        p3[cfg]["gpu_quiet_check"] = _quiet(os.path.dirname(f))
    (runs / "part3_rtx-5090-workstation.json").write_text(json.dumps(p3, indent=2) + "\n")

    if args.thor_dir:
        for name in ("part2_jetson-agx-thor.json", "part2_jetson-agx-thor_with_compile.json"):
            f = os.path.join(args.thor_dir, name)
            if os.path.exists(f):
                (runs / name).write_text(open(f).read())
        t3 = {}
        for cfg in ("default_on", "fixed2_on", "fixed2_off"):
            f = os.path.join(args.thor_dir, f"part3_jetson-agx-thor_{cfg.replace('_', '_graph')}.json")
            t3[cfg] = json.load(open(f)) if os.path.exists(f) else {"status": "not established"}
            state = os.path.join(args.thor_dir, f"thor_state_part3_{cfg}.txt")
            if os.path.exists(state):
                t3[cfg]["board_gpu_processes_before"] = open(state).read().splitlines()[1:]
        (runs / "part3_jetson-agx-thor.json").write_text(json.dumps(t3, indent=2) + "\n")

    with open(runs / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "machine", "item", "metric", "value"])
        for r in tp:
            if "total_fps" in r:
                w.writerow([1, "rtx-5090-workstation", r["backend"], "total_fps_mean", round(r["total_fps"]["mean"], 1)])
                w.writerow([1, "rtx-5090-workstation", r["backend"], "collection_fps_mean", round(r["collection_fps"]["mean"], 1)])
                w.writerow([1, "rtx-5090-workstation", r["backend"], "vram_peak_gb", r["vram_gb"]["peak"]])
        for b, r in ttr.get("runs", {}).items():
            if r.get("threshold_train_s") is not None:
                w.writerow([1, "rtx-5090-workstation", b, "time_to_threshold_s", round(r["threshold_train_s"], 1)])
        for r in tr:
            if r.get("success_rate") is not None:
                w.writerow([1, "rtx-5090-workstation", f"{r['trained_on']}->{r['played_on']}", "success_rate", r["success_rate"]])
        for name in ("part2_rtx-5090-workstation.json", "part2_jetson-agx-thor.json"):
            if (runs / name).exists():
                d = json.loads((runs / name).read_text())
                for row in d["sizes"]:
                    for impl in ("warp", "torch_eager", "torch_compile_extra"):
                        if impl in row:
                            w.writerow([2, d["machine"], f"{impl}@{row['num_envs']}", "median_ms", round(row[impl]["median_ms"], 4)])
        for name in ("part3_rtx-5090-workstation.json", "part3_jetson-agx-thor.json"):
            if (runs / name).exists():
                d = json.loads((runs / name).read_text())
                for cfg, r in d.items():
                    if "steps_per_s" in r:
                        w.writerow([3, r["machine"], cfg, "steps_per_s", round(r["steps_per_s"], 2)])


if __name__ == "__main__":
    main()
