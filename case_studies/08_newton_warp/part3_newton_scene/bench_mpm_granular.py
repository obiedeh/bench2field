"""Time Newton's shipped MPM granular example headless, without rendering.

Case study 08, Part 3. The scene is ``newton.examples.mpm.example_mpm_granular``
as shipped: a block of sand (about 227,000 particles at the default 0.1 m voxel
size) emitted above a static cube and the ground, implicit MPM solver. The
example class is built with Newton's null viewer and stepped directly; nothing
is rendered. Protocol from ``PLAN.md``: 100 warm-up steps, 1,000 timed steps,
the device synchronised before and after the timed block, steps per second =
1,000 / wall time. One step is one call of the example's ``step()`` (one 60 Hz
frame, which is ``--substeps`` solver substeps).

CUDA graphs: the example captures one only with ``--grid-type fixed`` and an
even substep count; its default configuration (sparse grid, one substep) runs
uncaptured. ``--graph off`` replaces the example's capture step with a no-op
before the example is built, so the same configuration can be timed both ways
(and still runs when the capture itself fails).

Usage::

    python bench_mpm_granular.py --label jetson-agx-thor --out result.json [--graph on|off] [example args...]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

WARMUP = 100
TIMED = 1_000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph", choices=["on", "off"], default="on", help="use the example's CUDA graph when it captures one")
    args, example_argv = ap.parse_known_args()

    import warp as wp

    import newton
    import newton.viewer
    from newton.examples.mpm.example_mpm_granular import Example

    wp.config.quiet = True
    ex_args = Example.create_parser().parse_args(example_argv)
    viewer = newton.viewer.ViewerNull()

    if args.graph == "off":
        # Skip the example's capture entirely, so a configuration whose capture fails can still run.
        def _no_capture(self):
            self.graph = None

        Example.capture = _no_capture

    t0 = time.perf_counter()
    example = Example(viewer, ex_args)
    wp.synchronize_device()
    build_s = time.perf_counter() - t0
    graph_captured = example.graph is not None

    for _ in range(WARMUP):
        example.step()
    wp.synchronize_device()

    dev = wp.get_device()
    t0 = time.perf_counter()
    for _ in range(TIMED):
        example.step()
    wp.synchronize_device()
    elapsed = time.perf_counter() - t0

    mem = None
    if dev.is_cuda:
        try:
            mem = wp.get_mempool_used_mem_high(dev)
        except Exception:  # older Warp without the high-water query
            mem = None

    result = {
        "case_study": "08_newton_warp",
        "part": 3,
        "machine": args.label,
        "device": dev.name,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {"newton": newton.__version__, "warp": wp.__version__, "python": platform.python_version()},
        "scene": "newton.examples.mpm.example_mpm_granular",
        "example_args": example_argv,
        "grid_type": ex_args.grid_type,
        "substeps_per_step": ex_args.substeps,
        "particle_count": int(example.model.particle_count),
        "graph_requested": args.graph,
        "graph_used": graph_captured,
        "warmup_steps": WARMUP,
        "timed_steps": TIMED,
        "build_s": build_s,
        "timed_wall_s": elapsed,
        "steps_per_s": TIMED / elapsed,
        "substeps_per_s": TIMED * ex_args.substeps / elapsed,
        "warp_mempool_peak_bytes": mem,
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
