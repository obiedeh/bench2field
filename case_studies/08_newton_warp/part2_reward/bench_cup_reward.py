"""Time the Warp cup-reward kernel against the PyTorch version on one GPU.

Protocol from ``PLAN.md`` Part 2: 4,096, 65,536 and 1,048,576 environments,
fp32, data already on the GPU, 50 warm-up and 1,000 timed launches, each
launch bracketed by CUDA events, median and p95 reported. Before timing, the
GPU outputs of both sides are compared (reward within 1e-6 absolute,
identical contact counts) and the result is stored with the timings.

``--compile`` adds a ``torch.compile`` row, which the plan does not ask for;
it is reported separately and labelled as an extra.

Usage::

    python bench_cup_reward.py --label rtx-5090-workstation --out result.json [--compile]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

import cup_reward as cr

SIZES = (4_096, 65_536, 1_048_576)
WARMUP = 50
TIMED = 1_000


def _stats(ms: list[float]) -> dict[str, float]:
    a = np.asarray(ms)
    return {"median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)), "mean_ms": float(a.mean())}


def time_torch(fn, args, torch) -> list[float]:
    """Per-launch CUDA-event times in ms for ``fn(*args)``."""
    for _ in range(WARMUP):
        fn(*args)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(TIMED)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(TIMED)]
    for i in range(TIMED):
        starts[i].record()
        fn(*args)
        ends[i].record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def time_warp(arrs, device, wp) -> list[float]:
    """Per-launch CUDA-event times in ms for one Warp kernel launch."""
    for _ in range(WARMUP):
        cr.launch_warp(arrs, device)
    wp.synchronize_device(device)
    starts = [wp.Event(device, enable_timing=True) for _ in range(TIMED)]
    ends = [wp.Event(device, enable_timing=True) for _ in range(TIMED)]
    for i in range(TIMED):
        wp.record_event(starts[i])
        cr.launch_warp(arrs, device)
        wp.record_event(ends[i])
    wp.synchronize_device(device)
    return [wp.get_event_elapsed_time(s, e) for s, e in zip(starts, ends)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="machine label, e.g. rtx-5090-workstation")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compile", action="store_true", help="also time torch.compile (extra, not in the plan)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    import warp as wp

    wp.init()
    device = "cuda:0"
    tdev = torch.device("cuda:0")
    result = {
        "case_study": "08_newton_warp",
        "part": 2,
        "machine": args.label,
        "gpu": torch.cuda.get_device_name(0),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {"warp": wp.__version__, "torch": torch.__version__, "python": platform.python_version()},
        "protocol": {"warmup": WARMUP, "timed": TIMED, "dtype": "float32", "tips_per_env": cr.TIPS_PER_ENV,
                     "timer": "CUDA events around each launch"},
        "sizes": [],
    }
    compiled = torch.compile(cr.reward_torch) if args.compile else None

    for n in SIZES:
        inputs = cr.make_inputs(n, seed=args.seed)
        targs = [torch.from_numpy(inputs[k]).to(tdev) for k in ("cup_pos", "goal_pos", "cup_quat", "tips")]
        arrs = cr.warp_arrays(inputs, device)

        cr.launch_warp(arrs, device)
        wp.synchronize_device(device)
        w_rew, w_con = arrs["reward"].numpy(), arrs["contacts"].numpy()
        t_rew, t_con = (x.cpu().numpy() for x in cr.reward_torch(*targs))
        match = {
            "reward_max_abs_diff": float(np.max(np.abs(w_rew - t_rew))),
            "contacts_identical": bool(np.array_equal(w_con, t_con)),
            "contacts_mismatched_envs": int(np.sum(w_con != t_con)),
            "mean_contacts": float(w_con.mean()),
        }
        match["pass"] = match["reward_max_abs_diff"] <= 1e-6 and match["contacts_identical"]

        row = {"num_envs": n, "match": match}
        row["warp"] = _stats(time_warp(arrs, device, wp))
        row["torch_eager"] = _stats(time_torch(cr.reward_torch, targs, torch))
        if compiled is not None:
            c_rew, c_con = (x.cpu().numpy() for x in compiled(*targs))
            row["torch_compile_extra"] = _stats(time_torch(compiled, targs, torch))
            row["torch_compile_extra"]["reward_max_abs_diff_vs_warp"] = float(np.max(np.abs(w_rew - c_rew)))
            row["torch_compile_extra"]["contacts_identical_vs_warp"] = bool(np.array_equal(w_con, c_con))
        row["speedup_eager_over_warp_median"] = row["torch_eager"]["median_ms"] / row["warp"]["median_ms"]
        result["sizes"].append(row)
        print(json.dumps(row))

    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
