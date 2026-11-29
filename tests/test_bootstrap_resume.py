"""Case study 09: a killed bootstrap task resumes to the same answer.

Builds a small synthetic subset (truth and two prediction sets), runs one
seed uninterrupted, then runs it again with a crash injected part way, resumes
it from the checkpoint and checks that every per-resample AP is identical.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "case_studies/09_single_node_slurm/bootstrap_ap.py"


def _module():
    spec = importlib.util.spec_from_file_location("bootstrap_ap_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _subset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    images = [{"id": i, "width": 100, "height": 100, "file_name": f"{i}.jpg"} for i in range(1, 21)]
    categories = [{"id": 1, "name": "cup"}, {"id": 2, "name": "die"}]
    annotations, ann_id = [], 0
    for image in images:
        for _ in range(int(rng.integers(0, 3))):
            ann_id += 1
            x, y = (float(v) for v in rng.uniform(0, 60, 2))
            annotations.append({"id": ann_id, "image_id": image["id"], "category_id": int(rng.integers(1, 3)),
                                "bbox": [x, y, 30., 30.], "iscrowd": 0, "area": 900.})
    subset = tmp_path / "subset"
    subset.mkdir()
    (subset / "truth.json").write_text(json.dumps(
        {"images": images, "annotations": annotations, "categories": categories}))
    for name, jitter in (("a_fp32", 2.), ("b_int8", 8.)):
        preds = []
        for row in annotations:
            dx, dy = (float(v) for v in rng.normal(0, jitter, 2))
            x, y, w, h = row["bbox"]
            preds.append({"image_id": row["image_id"], "category_id": row["category_id"],
                          "bbox": [min(max(0., x + dx), 100. - w), min(max(0., y + dy), 100. - h), w, h],
                          "score": float(rng.uniform(.3, 1.))})
        for image in images[::4]:
            preds.append({"image_id": image["id"], "category_id": 1,
                          "bbox": [5., 5., 10., 10.], "score": float(rng.uniform(0, .5))})
        (subset / name).mkdir()
        (subset / name / "predictions.json").write_text(json.dumps({"predictions": preds}))
    return subset


def test_resume_after_crash_matches_uninterrupted(tmp_path, monkeypatch):
    mod = _module()
    subset = _subset(tmp_path)
    clean = mod.run(5, 25, tmp_path / "clean", subset=subset, checkpoint_every=4)

    real = mod.score_resample
    calls = {"n": 0}

    def crashing(resampler, picks):
        calls["n"] += 1
        if calls["n"] == 11:
            raise KeyboardInterrupt("simulated kill")
        return real(resampler, picks)

    out = tmp_path / "killed"
    monkeypatch.setattr(mod, "score_resample", crashing)
    with pytest.raises(KeyboardInterrupt):
        mod.run(5, 25, out, subset=subset, checkpoint_every=4)
    saved = json.loads((out / "seed_5.checkpoint.json").read_text())
    assert len(saved["ap"]) == 8  # last checkpoint before the kill at resample 11
    monkeypatch.setattr(mod, "score_resample", real)
    resumed = mod.run(5, 25, out, subset=subset, checkpoint_every=4)

    assert resumed["ap"] == clean["ap"]
    assert not (out / "seed_5.checkpoint.json").exists()
    events = [json.loads(line)["event"] for line in (out / "seed_5.events.jsonl").read_text().splitlines()]
    assert events == ["start", "resume", "finish"]


def test_resample_depends_only_on_seed_and_index():
    mod = _module()
    a = mod.resample_indices(3, 17, 500)
    assert np.array_equal(a, mod.resample_indices(3, 17, 500))
    assert not np.array_equal(a, mod.resample_indices(3, 18, 500))
    assert not np.array_equal(a, mod.resample_indices(4, 17, 500))


def test_identity_resample_equals_direct_score(tmp_path):
    mod = _module()
    from bench2field.accuracy import evaluate

    subset = _subset(tmp_path)
    truth, variants, _ = mod.load_inputs(subset)
    scores = mod.score_resample(mod.Resampler(truth, variants), np.arange(len(truth["images"])))
    for name, preds in variants.items():
        assert scores[name] == evaluate(truth, preds)["mean_ap_at_declared_iou"]


def test_checkpoint_from_other_settings_is_refused(tmp_path):
    mod = _module()
    subset = _subset(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "seed_1.checkpoint.json").write_text(json.dumps(
        {"schema": mod.SCHEMA, "seed": 1, "resamples": 99, "ap": []}))
    with pytest.raises(ValueError, match="other inputs or settings"):
        mod.run(1, 10, out, subset=subset)
