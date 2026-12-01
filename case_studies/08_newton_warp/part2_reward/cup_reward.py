"""Batched cup-pose reward and fingertip contact count, in Warp and in PyTorch.

Case study 08, Part 2. The computation is fixed by ``PLAN.md``:

* position term ``exp(-|p - g| / 0.05)``, with ``p`` the cup position and ``g``
  the goal position;
* upright term ``max(0, z_cup . z_world) ** 2``, where ``z_cup`` is the cup's
  local z axis rotated into the world; for a unit quaternion ``(x, y, z, w)``
  that dot product is ``1 - 2 (x^2 + y^2)``;
* reward = position term times upright term;
* contact count per environment: the number of fingertip points whose distance
  to the cup surface is at most 5 mm. The cup is modelled as a capsule along
  its local z axis, centred on ``p``, with radius ``CUP_RADIUS`` and segment
  half length ``CUP_HALF_HEIGHT``.

Choices the plan left open, made before any timed run and kept for every run:
four fingertip points per environment, a 40 mm cup radius and a 50 mm segment
half length, fp32 throughout, quaternions stored as ``(x, y, z, w)``.

Both implementations evaluate the same expressions in the same order so that
the contact count (a threshold test) agrees exactly and the reward agrees to
float rounding. ``make_inputs`` builds a seeded batch in NumPy so the same data
feeds both sides; half of the fingertip points are placed within 20 mm of the
surface so the contact test is exercised on both sides of its threshold.
"""

from __future__ import annotations

import numpy as np

SIGMA = 0.05
CONTACT_TOL = 0.005
CUP_RADIUS = 0.04
CUP_HALF_HEIGHT = 0.05
TIPS_PER_ENV = 4


def make_inputs(num_envs: int, seed: int = 0, tips: int = TIPS_PER_ENV) -> dict[str, np.ndarray]:
    """Return a seeded fp32 batch: cup and goal positions, cup quaternions, fingertip points.

    Shapes: ``cup_pos`` and ``goal_pos`` (N, 3), ``cup_quat`` (N, 4) as unit
    ``(x, y, z, w)``, ``tips`` (N, K, 3). Half of the fingertip points sit at a
    random point of the capsule surface pushed out or in by up to 20 mm along
    the surface normal; the other half are spread through a 0.2 m box around
    the cup.
    """
    rng = np.random.default_rng(seed)
    cup_pos = rng.uniform(-0.3, 0.3, (num_envs, 3))
    goal_pos = cup_pos + rng.normal(0.0, 0.05, (num_envs, 3))
    q = rng.normal(0.0, 1.0, (num_envs, 4))
    # Bias towards upright so the upright term is not mostly zero.
    q[:, 3] += 2.0
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    axis = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)

    s = rng.uniform(-CUP_HALF_HEIGHT, CUP_HALF_HEIGHT, (num_envs, tips))
    radial = rng.normal(0.0, 1.0, (num_envs, tips, 3))
    radial -= (radial @ axis[:, :, None]) * axis[:, None, :]
    radial /= np.linalg.norm(radial, axis=2, keepdims=True)
    offset = rng.uniform(-0.02, 0.02, (num_envs, tips, 1))
    near = cup_pos[:, None, :] + s[..., None] * axis[:, None, :] + (CUP_RADIUS + offset) * radial
    far = cup_pos[:, None, :] + rng.uniform(-0.1, 0.1, (num_envs, tips, 3))
    pick_near = rng.random((num_envs, tips, 1)) < 0.5
    tip_pts = np.where(pick_near, near, far)

    return {
        "cup_pos": cup_pos.astype(np.float32),
        "goal_pos": goal_pos.astype(np.float32),
        "cup_quat": q.astype(np.float32),
        "tips": tip_pts.astype(np.float32),
    }


# --------------------------------------------------------------------------- PyTorch


def reward_torch(cup_pos, goal_pos, cup_quat, tips):
    """PyTorch reference. Returns ``(reward (N,), contacts (N,) int32)``.

    Written component by component in the same order as the Warp kernel, so
    the threshold test sees the same rounding on both sides.
    """
    import torch

    d = cup_pos - goal_pos
    dist = torch.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
    pos_term = torch.exp(-dist / SIGMA)

    x, y, z, w = cup_quat[:, 0], cup_quat[:, 1], cup_quat[:, 2], cup_quat[:, 3]
    up = 1.0 - 2.0 * (x * x + y * y)
    upright = torch.clamp(up, min=0.0)
    reward = pos_term * (upright * upright)

    ax = (2.0 * (x * z + w * y))[:, None]
    ay = (2.0 * (y * z - w * x))[:, None]
    az = up[:, None]
    vx = tips[:, :, 0] - cup_pos[:, 0:1]
    vy = tips[:, :, 1] - cup_pos[:, 1:2]
    vz = tips[:, :, 2] - cup_pos[:, 2:3]
    s = torch.clamp(vx * ax + vy * ay + vz * az, -CUP_HALF_HEIGHT, CUP_HALF_HEIGHT)
    rx = vx - s * ax
    ry = vy - s * ay
    rz = vz - s * az
    surf = torch.sqrt(rx * rx + ry * ry + rz * rz) - CUP_RADIUS
    contacts = (torch.abs(surf) <= CONTACT_TOL).sum(dim=1, dtype=torch.int32)
    return reward, contacts


# --------------------------------------------------------------------------- Warp

_KERNEL = None


def _build_kernel():
    """Define the Warp kernel on first use, so importing this module needs no Warp."""
    import warp as wp

    @wp.kernel
    def cup_reward_kernel(
        cup_pos: wp.array(dtype=wp.vec3),
        goal_pos: wp.array(dtype=wp.vec3),
        cup_quat: wp.array(dtype=wp.vec4),
        tips: wp.array2d(dtype=wp.vec3),
        reward: wp.array(dtype=wp.float32),
        contacts: wp.array(dtype=wp.int32),
    ):
        """One thread per environment: reward, then the K fingertip tests."""
        i = wp.tid()
        p = cup_pos[i]
        g = goal_pos[i]
        dx = p[0] - g[0]
        dy = p[1] - g[1]
        dz = p[2] - g[2]
        dist = wp.sqrt(dx * dx + dy * dy + dz * dz)
        pos_term = wp.exp(-dist / wp.float32(SIGMA))

        q = cup_quat[i]
        x = q[0]
        y = q[1]
        z = q[2]
        w = q[3]
        up = wp.float32(1.0) - wp.float32(2.0) * (x * x + y * y)
        upright = wp.max(up, wp.float32(0.0))
        reward[i] = pos_term * (upright * upright)

        ax = wp.float32(2.0) * (x * z + w * y)
        ay = wp.float32(2.0) * (y * z - w * x)
        az = up
        count = int(0)
        for k in range(tips.shape[1]):
            t = tips[i, k]
            vx = t[0] - p[0]
            vy = t[1] - p[1]
            vz = t[2] - p[2]
            s = wp.clamp(vx * ax + vy * ay + vz * az, wp.float32(-CUP_HALF_HEIGHT), wp.float32(CUP_HALF_HEIGHT))
            rx = vx - s * ax
            ry = vy - s * ay
            rz = vz - s * az
            surf = wp.sqrt(rx * rx + ry * ry + rz * rz) - wp.float32(CUP_RADIUS)
            if wp.abs(surf) <= wp.float32(CONTACT_TOL):
                count += 1
        contacts[i] = count

    return cup_reward_kernel


def warp_kernel():
    """Return the compiled-on-demand Warp kernel (built once per process)."""
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _build_kernel()
    return _KERNEL


def warp_arrays(inputs: dict[str, np.ndarray], device: str):
    """Copy a ``make_inputs`` batch to Warp arrays on ``device`` and allocate the outputs."""
    import warp as wp

    n = inputs["cup_pos"].shape[0]
    return {
        "cup_pos": wp.array(inputs["cup_pos"], dtype=wp.vec3, device=device),
        "goal_pos": wp.array(inputs["goal_pos"], dtype=wp.vec3, device=device),
        "cup_quat": wp.array(inputs["cup_quat"], dtype=wp.vec4, device=device),
        "tips": wp.array(inputs["tips"], dtype=wp.vec3, device=device),
        "reward": wp.zeros(n, dtype=wp.float32, device=device),
        "contacts": wp.zeros(n, dtype=wp.int32, device=device),
    }


def launch_warp(arrs, device: str) -> None:
    """Launch the kernel once over every environment in ``arrs``."""
    import warp as wp

    n = arrs["cup_pos"].shape[0]
    wp.launch(
        warp_kernel(),
        dim=n,
        inputs=[arrs["cup_pos"], arrs["goal_pos"], arrs["cup_quat"], arrs["tips"]],
        outputs=[arrs["reward"], arrs["contacts"]],
        device=device,
    )


def reward_warp(inputs: dict[str, np.ndarray], device: str = "cpu"):
    """Run the Warp kernel on a NumPy batch and return ``(reward, contacts)`` as NumPy arrays."""
    import warp as wp

    arrs = warp_arrays(inputs, device)
    launch_warp(arrs, device)
    wp.synchronize_device(device)
    return arrs["reward"].numpy(), arrs["contacts"].numpy()
