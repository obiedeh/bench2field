"""Case study 08, Part 2: the Warp cup-reward kernel matches the PyTorch version.

Runs on the CPU, so it needs no GPU: Warp compiles the kernel for its CPU
device and PyTorch runs on the CPU. Reward within 1e-6 absolute and identical
contact counts, the match criterion fixed in the case study's PLAN.md. Skips
when Warp or PyTorch is not installed. Also checks the committed Part 2
result files, when present, recorded a passing GPU match for every size.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

CASE = Path(__file__).resolve().parents[1] / "case_studies" / "08_newton_warp"
sys.path.insert(0, str(CASE / "part2_reward"))

import cup_reward as cr  # noqa: E402


def test_inputs_are_seeded_unit_quaternions_with_near_surface_tips():
    a = cr.make_inputs(512, seed=3)
    b = cr.make_inputs(512, seed=3)
    for k in a:
        assert a[k].dtype == np.float32
        assert np.array_equal(a[k], b[k])
    assert np.allclose(np.linalg.norm(a["cup_quat"], axis=1), 1.0, atol=1e-6)
    assert a["tips"].shape == (512, cr.TIPS_PER_ENV, 3)


def test_warp_cpu_matches_torch_cpu():
    torch = pytest.importorskip("torch")
    wp = pytest.importorskip("warp")
    wp.config.quiet = True
    inputs = cr.make_inputs(4096, seed=0)
    w_rew, w_con = cr.reward_warp(inputs, device="cpu")
    t_rew, t_con = cr.reward_torch(*(torch.from_numpy(inputs[k]) for k in ("cup_pos", "goal_pos", "cup_quat", "tips")))
    assert np.max(np.abs(w_rew - t_rew.numpy())) <= 1e-6
    assert np.array_equal(w_con, t_con.numpy())
    # The batch exercises both sides of the contact threshold.
    assert 0 < w_con.sum() < w_con.size * cr.TIPS_PER_ENV
    assert 0.0 < w_rew.max() <= 1.0


def test_torch_reward_against_a_hand_case():
    torch = pytest.importorskip("torch")
    cup = torch.tensor([[0.0, 0.0, 0.0]])
    goal = torch.tensor([[0.0, 0.0, 0.05]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    # On the side wall, 3 mm outside, 6 mm outside, on the top cap, far away.
    tips = torch.tensor([[[cr.CUP_RADIUS + 0.003, 0.0, 0.0], [0.0, cr.CUP_RADIUS + 0.006, 0.0],
                          [0.0, 0.0, cr.CUP_HALF_HEIGHT + cr.CUP_RADIUS], [1.0, 1.0, 1.0]]])
    reward, contacts = cr.reward_torch(cup, goal, quat, tips)
    assert reward.item() == pytest.approx(np.exp(-1.0), abs=1e-6)
    assert contacts.item() == 2


@pytest.mark.parametrize("path", sorted(CASE.glob("runs/part2_*.json")), ids=lambda p: p.name)
def test_committed_part2_runs_recorded_a_passing_match(path):
    data = json.loads(path.read_text())
    assert [row["num_envs"] for row in data["sizes"]] == [4_096, 65_536, 1_048_576]
    for row in data["sizes"]:
        assert row["match"]["pass"], row["num_envs"]
        assert row["warp"]["median_ms"] > 0 and row["torch_eager"]["median_ms"] > 0
