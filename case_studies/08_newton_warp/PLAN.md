# Case study 08 plan: Newton and Warp on the RTX 5090 and the Jetson AGX Thor

Written 2026-11-28, before any run. Three parts, each with its question,
protocol and what is recorded. Nothing below is fitted to a result.

## Part 1: Isaac Lab 3.0, Newton against PhysX, one manipulation task

**Question.** On the rtx-5090-workstation, how do Newton (`newton_mjwarp`) and
PhysX compare for training a manipulation policy in Isaac Lab, and does a
policy trained on one run on the other?

| Item | Fixed value |
|---|---|
| Software | Isaac Lab v3.0.0 (git tag), Isaac Sim 6.2.0 (the release v3.0.0 targets), pip install on `/mnt/backup` |
| Task | `Isaac-Lift-Franka`, RSL-RL PPO, its shipped training config |
| Backends | `newton_mjwarp`, `ovphysx`, `isaacsim_physx` (the three NVIDIA benchmarks for this task) |
| Throughput protocol | NVIDIA's published one: 8192 environments, seed 42, 10 measured iterations after warm-up, headless, no rendering |
| Recorded | total FPS and collection FPS (mean, std, peak), peak and mean VRAM, GPU utilisation |
| Reference | NVIDIA's Isaac Lab v3.0.0 `environment-performance-release.csv`, 2026-10-12 rows (RTX PRO 6000 Blackwell): total FPS 318,651 newton_mjwarp, 157,656 ovphysx, 164,777 isaacsim_physx |
| Time to reward | one full training run per backend, 8192 environments, seed 42, the config's own iteration count. Threshold fixed now: mean episode reward reaching 80 percent of the highest mean reward any of the three runs reaches. Recorded: wall time and iteration at the threshold, final reward |
| Transfer | each final policy played on every backend, 100 episodes, 1024 environments, seed 7: the task's success term (object lifted to the commanded height) as a rate, with a 95 percent Wilson interval |

## Part 2: one hand-written Warp kernel against PyTorch

**Question.** Is a hand-written Warp kernel for a robotics reward worth it
against the same computation in PyTorch on the GPU?

| Item | Fixed value |
|---|---|
| Computation | batched cup-pose reward of the Synria cup task: position term `exp(-|p - g| / 0.05)` times upright term `max(0, z_cup . z_world)^2`, plus a contact count per environment (fingertip points within 5 mm of the cup surface, modelled as a capsule) |
| Sizes | 4,096, 65,536 and 1,048,576 environments, fp32 |
| Timing | CUDA events, 50 warm-up and 1,000 timed launches, median and p95, kernel only (data already on the GPU) |
| Match | Warp and PyTorch outputs within 1e-6 absolute on the reward and identical contact counts, checked by a test that runs on the CPU where no GPU exists |
| Machines | rtx-5090-workstation; jetson-agx-thor if Warp installs there in user space |

## Part 3: one Newton deformable or granular scene

**Question.** What simulation rate does a Newton deformable scene reach on the
workstation and on the Thor?

| Item | Fixed value |
|---|---|
| Scene | a shipped Newton example: cloth draped over a body, or an MPM granular fill, whichever runs on both machines from the same Newton release |
| Protocol | headless, no rendering, 100 warm-up steps, 1,000 timed steps, CUDA graph on if the example supports it, recorded both ways when it does |
| Recorded | steps per second, particle or vertex count, peak GPU memory, Newton and Warp versions |
| Machines | rtx-5090-workstation and jetson-agx-thor (user-space virtual environment only on the board) |

## Done when

Three measured tables, a friction log, and the roadmap item ticked. Anything
not reached is listed as not established, with the reason.
