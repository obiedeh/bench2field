"""One seed of a paired bootstrap of the case study 01 detector accuracy.

A job array runs this script once per seed (``--seed``, usually the array
task id). Each resample draws the evaluation images with replacement and
scores every saved prediction set on that same resample with the repository's
scorer (``bench2field.accuracy.evaluate``), so differences between variants
are paired.

The resample for index ``i`` of seed ``s`` comes from
``numpy.random.default_rng([s, i])`` and depends on nothing else. A task that
is killed and started again reads its checkpoint, skips the resamples it
already scored and draws the rest exactly as an uninterrupted task would.

Checkpoints are written every ``--checkpoint-every`` resamples to a temporary
file and moved into place with ``os.replace``, so a kill at any moment leaves
either the previous checkpoint or the new one, never half of one. The
checkpoint records the SHA-256 of every input; a checkpoint made from other
inputs or settings is refused rather than mixed in.

Usage::

    python bootstrap_ap.py --seed 3 --resamples 200 --out-dir runs/sweep

Writes ``<out-dir>/seed_<s>.json`` when done and keeps
``<out-dir>/seed_<s>.checkpoint.json`` while running. Every start, resume
and finish is appended to ``<out-dir>/seed_<s>.events.jsonl`` with a UTC
timestamp, the SLURM job id and restart count when present, and the number of
resamples already done.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bench2field.accuracy import evaluate  # noqa: E402

DEFAULT_SUBSET = ROOT / "case_studies/01_perception_detector/accuracy/val2017_subset500"
SCHEMA = "bootstrap-ap-1"


def sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(subset: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, str]]:
    """Read the truth manifest and every variant's predictions under ``subset``.

    Returns the truth, the predictions keyed by variant directory name, and
    the SHA-256 of every file read, keyed by its path relative to ``subset``.
    """
    truth_path = subset / "truth.json"
    hashes = {"truth.json": sha256(truth_path)}
    truth = json.loads(truth_path.read_bytes())
    variants: dict[str, dict[str, Any]] = {}
    for pred in sorted(subset.glob("*/predictions.json")):
        name = pred.parent.name
        hashes[f"{name}/predictions.json"] = sha256(pred)
        variants[name] = json.loads(pred.read_bytes())
    if not variants:
        raise ValueError(f"no */predictions.json under {subset}")
    return truth, variants, hashes


def resample_indices(seed: int, index: int, n: int) -> np.ndarray:
    """Positions of the ``n`` images drawn, with replacement, for resample ``index`` of ``seed``."""
    return np.random.default_rng([seed, index]).integers(0, n, size=n)


class Resampler:
    """Builds resampled truth and prediction sets with a fresh image id per draw.

    The scorer keys images by id, so an image drawn twice is given two ids and
    its annotations and predictions are copied under each.
    """

    def __init__(self, truth: dict[str, Any], variants: dict[str, dict[str, Any]]):
        self.truth = truth
        self.images = sorted(truth["images"], key=lambda r: r["id"])
        self.ann_by_image: dict[int, list[dict[str, Any]]] = {}
        for row in truth["annotations"]:
            self.ann_by_image.setdefault(row["image_id"], []).append(row)
        self.pred_by_image: dict[str, dict[int, list[dict[str, Any]]]] = {}
        for name, preds in variants.items():
            grouped: dict[int, list[tuple[int, dict[str, Any]]]] = {}
            for index, row in enumerate(preds["predictions"]):
                grouped.setdefault(row["image_id"], []).append((index, row))
            self.pred_by_image[name] = grouped

    def truth_for(self, picks: np.ndarray) -> dict[str, Any]:
        """Truth manifest for the drawn image positions."""
        images, annotations = [], []
        ann_id = 0
        for new_id, pos in enumerate(picks.tolist(), start=1):
            image = self.images[pos]
            images.append({**image, "id": new_id})
            for row in self.ann_by_image.get(image["id"], []):
                ann_id += 1
                annotations.append({**row, "id": ann_id, "image_id": new_id})
        return {"images": images, "annotations": annotations,
                "categories": self.truth["categories"]}

    def predictions_for(self, name: str, picks: np.ndarray) -> dict[str, Any]:
        """Prediction set of variant ``name`` for the drawn image positions.

        Rows keep the saved file's order (then draw order for a repeated
        image), because the scorer breaks score ties by input order: the
        identity resample then reproduces the committed score exactly.
        """
        grouped = self.pred_by_image[name]
        keyed = []
        for new_id, pos in enumerate(picks.tolist(), start=1):
            for index, row in grouped.get(self.images[pos]["id"], []):
                keyed.append((index, new_id, row))
        keyed.sort(key=lambda k: (k[0], k[1]))
        return {"predictions": [{**row, "image_id": new_id} for _, new_id, row in keyed]}


def score_resample(resampler: Resampler, picks: np.ndarray) -> dict[str, float | None]:
    """AP at IoU 0.5 of every variant on one resample."""
    truth = resampler.truth_for(picks)
    return {name: evaluate(truth, resampler.predictions_for(name, picks))["mean_ap_at_declared_iou"]
            for name in resampler.pred_by_image}


def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _event(path: Path, kind: str, done: int, **extra: Any) -> None:
    row = {"event": kind, "utc": datetime.now(timezone.utc).isoformat(), "done": done,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
           "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
           "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT"), **extra}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def run(seed: int, resamples: int, out_dir: Path, *, subset: Path = DEFAULT_SUBSET,
        checkpoint_every: int = 10) -> dict[str, Any]:
    """Run or resume one seed and return the finished record."""
    if resamples <= 0 or checkpoint_every <= 0:
        raise ValueError("resamples and checkpoint interval must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"seed_{seed}.json"
    ckpt = out_dir / f"seed_{seed}.checkpoint.json"
    events = out_dir / f"seed_{seed}.events.jsonl"
    truth, variants, hashes = load_inputs(subset)
    settings = {"schema": SCHEMA, "seed": seed, "resamples": resamples,
                "inputs_sha256": hashes, "script_sha256": sha256(Path(__file__)),
                "metric": "mean_ap_at_declared_iou, IoU 0.5, bench2field.accuracy.evaluate"}
    if final.exists():
        done_record = json.loads(final.read_text())
        if {k: done_record.get(k) for k in settings} != settings:
            raise ValueError(f"{final} exists with other settings; refusing to overwrite")
        _event(events, "already_done", resamples)
        return done_record
    ap: list[dict[str, float | None]] = []
    if ckpt.exists():
        saved = json.loads(ckpt.read_text())
        if {k: saved.get(k) for k in settings} != settings:
            raise ValueError(f"{ckpt} was made from other inputs or settings; refusing to resume")
        ap = saved["ap"]
        _event(events, "resume", len(ap))
    else:
        _event(events, "start", 0)
    resampler = Resampler(truth, variants)
    n = len(resampler.images)
    t0 = time.perf_counter()
    for i in range(len(ap), resamples):
        ap.append(score_resample(resampler, resample_indices(seed, i, n)))
        if (i + 1) % checkpoint_every == 0 and i + 1 < resamples:
            _write_atomic(ckpt, {**settings, "ap": ap})
    record = {**settings, "ap": ap, "variants": sorted(variants),
              "images_per_resample": n,
              "last_segment_seconds": time.perf_counter() - t0}
    _write_atomic(final, record)
    ckpt.unlink(missing_ok=True)
    _event(events, "finish", resamples)
    return record


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=None,
                   help="bootstrap seed; defaults to SLURM_ARRAY_TASK_ID")
    p.add_argument("--resamples", type=int, default=200)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--subset", type=Path, default=DEFAULT_SUBSET)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    seed = a.seed if a.seed is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    rec = run(seed, a.resamples, a.out_dir, subset=a.subset, checkpoint_every=a.checkpoint_every)
    print(f"seed {seed}: {len(rec['ap'])} resamples done -> {a.out_dir}/seed_{seed}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
