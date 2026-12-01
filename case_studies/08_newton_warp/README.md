# Case study 08: Newton and Warp on the RTX 5090 and the Jetson AGX Thor

**Questions** (fixed in [PLAN.md](PLAN.md) before any run):

1. On the rtx-5090-workstation, how do Newton (`newton_mjwarp`) and PhysX
   compare for training a manipulation policy in Isaac Lab 3.0? Does a policy
   trained on one backend run on the others?
2. Is a hand-written Warp kernel for a robotics reward worth writing, compared
   with the same computation in PyTorch on the GPU?
3. What simulation rate does a Newton granular (MPM) scene reach on the
   workstation and on the jetson-agx-thor?

Every number below comes from a record under `runs/`, written by
[summarize.py](summarize.py) from the raw run files. Every error and
workaround, in the order met, is in [FRICTION_LOG.md](FRICTION_LOG.md).

**Status (2026-11-30):** all three parts are measured. The three full
training runs and the nine transfer evaluations finished on the
rtx-5090-workstation on 2026-11-29 with no other GPU process present.

## Setup

| | rtx-5090-workstation | jetson-agx-thor |
|---|---|---|
| GPU | GeForce RTX 5090, 32 GB | Thor (L4T R39.2.2), power mode 120 W |
| Part 1 stack | Isaac Lab v3.0.0 (tag), Isaac Sim 6.2.0 pip, RSL-RL 5.5.1, PyTorch 2.11.0+cu130, Newton 1.6.1, MuJoCo Warp 3.12.0, ovphysx 0.6.4 | not run |
| Parts 2 and 3 | Warp 1.17.0, Newton 1.6.1, PyTorch 2.11.0+cu130 | Warp 1.17.0, Newton 1.6.1, PyTorch 2.14.1+cu130, user-space virtual environment |
| Other GPU work | another job's Isaac Sim 6.1 processes come and go. Every timed step waited for 5 minutes with no other compute process on the GPU (30 polls, 10 s apart). The GPU was also sampled every 15 s during each run. No other process appeared during any committed run (`gpu_quiet_check` and `other_gpu_processes_during_run` in the records) | a vLLM server (Cosmos Reason 2 2B) stayed resident with 30 GB, idle, during every Thor run. It was left running and recorded with each run |

## Part 1: Isaac-Lift-Franka, Newton against PhysX

### Throughput

NVIDIA's protocol: 8,192 environments, seed 42, 10 measured RSL-RL
iterations, headless, no rendering. Each backend got one discarded warm-up
run first, so caches were warm, as in NVIDIA's "WARM" entries. FPS counts
environment steps per second. Total covers collection plus the policy update,
and collection covers rollouts plus policy inference.

| Backend | Total FPS mean (std, peak), 5090 | NVIDIA reference, RTX PRO 6000 Blackwell | Collection FPS mean, 5090 (NVIDIA) | VRAM mean / peak GB, 5090 (NVIDIA) | GPU util mean %, 5090 (NVIDIA) |
|---|---|---|---|---|---|
| `newton_mjwarp` | **358,999** (78,070, 384,512) | 318,651 (102,751, 352,210) | 535,742 (455,387) | 6.99 / 7.79 (5.41 / 7.46) | 64.3 (41.3) |
| `ovphysx` | **159,380** (12,573, 167,219) | 157,656 (17,322, 165,299) | 186,066 (183,380) | 11.61 / 12.04 (11.11 / 11.71) | 45.6 (49.8) |
| `isaacsim_physx` | **193,944** (20,748, 209,596) | 164,777 (20,521, 174,990) | 236,239 (194,789) | 11.46 / 11.98 (14.74 / 15.37) | 62.1 (50.4) |

NVIDIA's numbers are the 2026-10-12 rows of Isaac Lab v3.0.0's
`docs/source/_static/benchmarks/environment-performance-release.csv`. They
were measured on a different GPU and CPU (RTX PRO 6000 Blackwell Server
Edition, Xeon Gold 5512U), so they are reference points and do not predict
this machine. On the 5090, Newton runs Lift-Franka at 2.3 times the total FPS
of OV PhysX and 1.9 times that of Isaac Sim PhysX, and it uses about 60 percent
of their VRAM. In every run the first measured iteration is the slow one (136,812, 124,208 and
137,037 total FPS for Newton, OV PhysX and Isaac Sim PhysX), so it pulls the
mean down and raises the std. Iterations 2 to 10 average 383,687, 163,288 and
200,267.

### Time to reward

Rule fixed before the runs: one full training run per backend (the
config's 15,000 iterations, 8,192 environments, seed 42). The threshold is 80
percent of the highest per-iteration mean episode reward any of the three
runs reaches. The table records the iteration and the training wall time at
which each run first reaches it, and the final reward.

| Backend | Iteration at threshold | Training time at threshold | Final / highest mean reward | Final success rate | Full run wall time | VRAM mean / peak GB |
|---|---|---|---|---|---|---|
| `newton_mjwarp` | not reached | not reached | 40.2 / 49.2 | 0.901 | 3.17 h | 7.78 / 8.19 |
| `ovphysx` | 2,489 | 4,718 s (1.31 h) | 86.4 / 92.7 | 0.985 | 8.13 h | 12.22 / 12.27 |
| `isaacsim_physx` | 2,675 | 3,730 s (1.04 h) | 75.5 / 91.3 | 0.983 | 5.81 h | 12.16 / 12.19 |

The threshold is 74.2 (80 percent of 92.7, the `ovphysx` peak). The rule
fixed before the runs assumed the mean episode reward means the same thing on
every backend. It does not: `newton_mjwarp` ends at a 90 percent success rate
with a highest reward of 49.2, while the two PhysX runs reach 98 percent with
rewards near 90. The reward terms are shaped by contact and object motion,
which each engine produces differently, so a shared reward threshold compares
the engines' reward scales, not how fast each learns the task. "Not reached"
here is therefore not evidence that Newton learns more slowly. A comparison on
success rate over training would answer that question, and it was not
planned or run. What the runs do show: the full 15,000 iterations took 3.17 h
on Newton against 5.81 h and 8.13 h on PhysX, and Newton's final policy
succeeds on 90 percent of episodes against 98 percent.

### Transfer

Each final policy is played on every backend: 1,024 environments, seed 7, the
task's play mode. The 100 episodes counted are the first full episode of
environments 0 to 99. This choice was fixed before any transfer run and does
not favour short episodes. Success is the task's `success` reward term's
sticky flag: the object reached the commanded pose while the gripper was in
contact. Each rate has a 95 percent Wilson interval, computed by
[eval_transfer.py](part1_isaaclab/eval_transfer.py). The success capture
counts as validated only if each diagonal cell (a policy played on the
backend it was trained on) is close to that training run's own final success
rate. It is: over all 1,024 first episodes the diagonal reads 0.862, 0.991
and 0.986 against training rates of 0.901, 0.985 and 0.983.

Success over the 100 counted episodes (95 percent Wilson interval):

| Trained on \ played on | `newton_mjwarp` | `ovphysx` | `isaacsim_physx` |
|---|---|---|---|
| `newton_mjwarp` | **100/100** (0.96 to 1.00) | 54/100 (0.44 to 0.63) | 57/100 (0.47 to 0.66) |
| `ovphysx` | 86/100 (0.78 to 0.91) | **100/100** (0.96 to 1.00) | 100/100 (0.96 to 1.00) |
| `isaacsim_physx` | 85/100 (0.77 to 0.91) | 100/100 (0.96 to 1.00) | **100/100** (0.96 to 1.00) |

Extra, not the planned metric: the first episode of all 1,024 environments.

| Trained on \ played on | `newton_mjwarp` | `ovphysx` | `isaacsim_physx` |
|---|---|---|---|
| `newton_mjwarp` | 0.862 | 0.498 | 0.530 |
| `ovphysx` | 0.555 | 0.991 | 0.991 |
| `isaacsim_physx` | 0.668 | 0.982 | 0.986 |

What this says:

- The two PhysX backends are interchangeable for this task: a policy trained
  on either one succeeds on 98 to 100 percent of episodes on the other.
- Moving between Newton and PhysX costs a lot in both directions. The Newton
  policy drops to about half its success rate on either PhysX backend. The
  PhysX policies keep 85 to 86 percent on Newton in the counted 100 episodes,
  but only 55 to 67 percent over all 1,024, so the counted subset flatters
  them here; the planned metric is reported as fixed, and both are shown.
- A policy that must run on both engines needs training on both, or
  randomization across them; this study did not test either.

## Part 2: a hand-written Warp kernel against PyTorch

The computation is a batched cup-pose reward:
`exp(-|p - g| / 0.05) * max(0, z_cup . z_world)^2`. It also counts, per
environment, the fingertip points within 5 mm of the cup surface, with the
cup modelled as a capsule. Choices the plan left open were fixed before
timing: 4 fingertip points, 40 mm cup radius, 50 mm half length. The Warp
kernel uses one thread per environment
([cup_reward.py](part2_reward/cup_reward.py)). The PyTorch version runs the
same expressions in the same order. The timing script is
[bench_cup_reward.py](part2_reward/bench_cup_reward.py). Each launch is timed
with CUDA events, after 50 warm-up and over 1,000 timed launches, with the
data already on the GPU.

**Match.** On both GPUs and every size, the reward agrees within 1.8e-7
absolute (the limit is 1e-6) and the contact counts are identical. The CPU
test `tests/test_newton_warp_cup_reward.py` checks the same criterion with
Warp's CPU device and PyTorch on the CPU.

| Environments | 5090 Warp median / p95 ms | 5090 PyTorch eager median / p95 ms | Eager / Warp | Thor Warp median / p95 ms | Thor PyTorch eager median / p95 ms | Eager / Warp |
|---|---|---|---|---|---|---|
| 4,096 | 0.0115 / 0.0131 | 0.194 / 0.203 | 16.9x | 0.0235 / 0.0255 | 0.350 / 0.368 | 14.9x |
| 65,536 | 0.0116 / 0.0130 | 0.196 / 0.206 | 17.0x | 0.0235 / 0.0255 | 0.353 / 0.370 | 15.1x |
| 1,048,576 | 0.0234 / 0.0235 | 0.539 / 0.544 | 23.1x | 0.631 / 0.715 | 4.486 / 4.562 | 7.1x |

Extra, not in the plan: `torch.compile` of the same PyTorch function, timed
the same way. It fuses the elementwise chain into a few Triton kernels and
closes most of the gap. On the Thor the compiled row comes from a second run
(`part2_jetson-agx-thor_with_compile.json`). In that run Warp took 0.026,
0.036 and 0.632 ms (median) and eager took 0.349, 0.356 and 4.549 ms, close to
the first run except Warp at 65,536 (0.036 ms against 0.024 ms).

| Environments | 5090 compiled median / p95 ms | Thor compiled median / p95 ms |
|---|---|---|
| 4,096 | 0.0294 / 0.0315 | 0.0623 / 0.1031 |
| 65,536 | 0.0343 / 0.0365 | 0.0679 / 0.1030 |
| 1,048,576 | 0.1210 / 0.1227 | 1.060 / 1.088 |

What this says:

- Up to 65,536 environments, both Warp numbers sit at the launch floor (about
  12 microseconds on the 5090, 24 on the Thor). Eager PyTorch runs the
  same arithmetic as a chain of separate elementwise kernels (not counted
  here), so it pays the launch floor once per kernel.
- At 1,048,576 environments on the 5090, Warp reads about 92 MB of inputs in
  0.0234 ms, which works out to about 3.9 TB/s. That is above the card's
  roughly 1.8 TB/s memory bandwidth, so we infer (we did not measure it) that
  most of the data comes from the 96 MB L2 cache. The protocol launches
  back to back over the same data and does not flush the cache, so treat
  0.023 ms as a warm-cache figure. A reward that reads freshly simulated state would be
  slower. On the Thor, whose L2 is much smaller, the same size costs 0.63 ms.
- `torch.compile` closes most of the gap: on the 5090, 2.5 to 5 times slower
  than Warp instead of 17 to 23 times. Warp stays ahead at every size on both
  machines. It also keeps the contact loop explicit and needs no compile step
  in the training process, beyond Warp's own one-time module build (0.7 s on
  the Thor).

## Part 3: Newton MPM granular fill

Newton's shipped `example_mpm_granular`: 226,981 sand particles emitted above
a static cube and the ground, implicit MPM solver, default arguments (sparse
grid, one substep per 60 Hz frame). It runs headless with the null viewer and
no rendering: 100 warm-up steps, then 1,000 timed steps
([bench_mpm_granular.py](part3_newton_scene/bench_mpm_granular.py)). One step
is one call of the example's `step()`. Peak memory is Warp's memory-pool high
water mark.

| Configuration | CUDA graph | 5090 steps/s | Thor steps/s | Peak GPU memory (both) |
|---|---|---|---|---|
| Shipped default (sparse grid, 1 substep) | not captured: the example captures only on a fixed grid with even substeps | **80.7** | **25.7** | 351 MB |
| Fixed grid, 2 substeps, graph on | capture fails on both machines (Warp CUDA error 906, see the friction log) | failed | failed | |
| Fixed grid, 2 substeps, graph off | off | 3.66 | 1.43 | 263 MB |

The 5090 runs the shipped scene 3.1 times faster than the Thor. At 60
simulated frames per second of sand, the 5090 runs faster than real time
(80.7 steps/s) and the Thor at about 0.43 of real time (25.7 steps/s). The
fixed-grid configuration is the only one in which the example tries a CUDA
graph. It is 22 times slower on the 5090 and 18 times slower on the Thor than
the sparse default, and its graph capture fails on both machines. So on Newton
1.6.1 with Warp 1.17.0 this scene gets no CUDA graph benefit, and the
sparse-grid default is both the fastest configuration and the only real-time
one.

## Not established

- Part 1 time to reward on a common scale: the planned reward threshold is
  not comparable across backends (see Time to reward), and a success-rate
  curve over training was not recorded.
- Part 1 run-to-run spread: one training run per backend, one seed.
- Part 1 on the jetson-agx-thor: not in the plan (Isaac Sim is not run there).
- Part 3 with a CUDA graph: the example's graph capture fails on both
  machines (Warp CUDA error 906 in a device-to-host copy during capture), and
  the shipped default never captures one. There is no graph-on number.
- The roadmap item lives in another repository and is not ticked from this
  worktree.

## Reproduce

Raw outputs (benchmark bundles, TensorBoard logs, checkpoints, per-step GPU
checks) are kept off the repository on the workstation's backup disk. The
chain that ran every timed rtx-5090-workstation step, with its quiet-GPU gate,
is described in the friction log. To rebuild the committed records:

```bash
python case_studies/08_newton_warp/summarize.py --root <run-root> --thor-dir <copy-of-thor-out>
pytest tests/test_newton_warp_cup_reward.py
```
