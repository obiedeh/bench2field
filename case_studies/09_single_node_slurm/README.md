# Case study 09: seeded evaluation sweeps as job arrays on single-node SLURM

**Status (2026-11-28):** measured on the rtx-5090-workstation. Eight bootstrap
seeds ran as one SLURM job array, one seed per task. One task was requeued
by the scheduler and one was killed with SIGKILL, both part way through. Both
resumed from their checkpoints, and all eight seeds gave per-resample AP
values identical, bit for bit, to an uninterrupted run of the same seeds.

**Single-node SLURM.** One node, one user, run in user space. This is not a
shared cluster: no other tenants, no fair-share, no accounting database, no
cgroup enforcement.

Question, workload and pass criteria, written before any job ran:
[PLAN.md](PLAN.md). Problems in the order they happened:
[FRICTION_LOG.md](FRICTION_LOG.md). Records: [runs/2026-11-28_sweep/](runs/2026-11-28_sweep/).

## What was run

| Item | Value |
|---|---|
| Machine | rtx-5090-workstation, Intel Core Ultra 9 285K (24 cores), Ubuntu 24.04, CPU only |
| Scheduler | SLURM 25.11.9 built from SchedMD's source, run as the user (`slurm/userspace_slurm.sh`); munge 0.5.15 from Ubuntu's packages on its own socket |
| Settings | one partition, 24 CPUs and 16,000 MB offered, `select/cons_tres`, `proctrack/linuxproc`, `CgroupPlugin=disabled`, `JobRequeue=1`, completions in `jobcomp/filetxt` |
| Workload | paired bootstrap of case study 01 detector AP at IoU 0.5 (`bootstrap_ap.py`): 500 val2017 images, eight saved prediction sets, the repository's scorer |
| Array | `--array=0-7`, one seed per task, 1 CPU and 1,500 MB each, `--requeue` (`slurm/bootstrap_array.sbatch`) |
| Per task | 200 resamples, each scoring all eight variants; checkpoint every 10 resamples, written atomically |
| Driver | `slurm/run_sweep.sh`: submits, fires the two kill tests at 60 checkpointed resamples, resubmits the killed task |
| Reference | the same eight seeds as plain processes, no scheduler, never interrupted |

## Results

### Resume

| Test | Seed | Checkpoint at kill | Resumed from | Kill to resumed start | Seed submit to end |
|---|---|---|---|---|---|
| none (six tasks) | 0, 1, 3, 4, 6, 7 | | | | 844 to 850 s |
| `scontrol requeue` | 2 | 60 | 60 | 148.9 s | 947 s |
| `kill -9` of the Python process, then `sbatch --array=5` | 5 | 60 | 60 | 3.6 s | 860 s |

All eight seeds: per-resample AP identical to the uninterrupted reference
(`timing.json`, `identical_to_uninterrupted_reference`). The result files
differ from the reference files only in their own timing field.

Work lost to a kill is at most the resamples scored after the last
checkpoint, nine at most with a checkpoint every ten; how many of those were
scored before each kill was not recorded.

### Queue, run and resume times

| Measure | Value | Source |
|---|---|---|
| Queue wait, eight tasks on 24 CPUs | 0 s for all eight (SLURM's records are to the second) | jobcomp |
| Queue wait, resubmitted seed 5 | 2 s | jobcomp |
| Run time, uninterrupted task | 844 to 850 s | jobcomp |
| Requeued seed 2: requeue to eligible | 121 s (requeued at 16:28:53, eligible at 16:30:54 local time) | jobcomp |
| Requeued seed 2: eligible to start | 28 s | jobcomp |
| Second attempts (140 resamples) | 543 s (seed 2), 592 s (seed 5) | jobcomp |
| Whole sweep, submit to last seed done | 948 s | driver.jsonl |
| Reference, eight plain processes | 863 s | reference/started_utc, finished_utc |

Most of the requeue cost is SLURM's own hold: a requeued batch job is not
eligible again for about two minutes. Resubmitting a failed task started
within 2 s. Under the scheduler, the six uninterrupted tasks took about as
long as the eight reference processes (844 to 850 s against 863 s wall), so
scheduling added no measurable cost to a running task.

### The evaluation itself

1,600 resamples (8 seeds of 200), paired on the same images. Difference to
`bench-5090_cuda_fp32`, AP at IoU 0.5, with the 2.5 to 97.5 percentile
interval of the paired difference:

| Variant | AP, full subset | Paired difference | Interval |
|---|---|---|---|
| bench-5090_tensorrt_fp32 | 0.6521 | +0.0000 | -0.0002 to +0.0004 |
| bench-thor_tensorrt_fp32 | 0.6522 | +0.0001 | -0.0001 to +0.0004 |
| field-orin_tensorrt_fp32 | 0.6522 | +0.0001 | -0.0001 to +0.0004 |
| bench-thor_tensorrt_fp16 | 0.6530 | +0.0009 | -0.0002 to +0.0033 |
| field-orin_tensorrt_fp16 | 0.6532 | +0.0011 | -0.0001 to +0.0035 |
| bench-thor_tensorrt_int8 | 0.6374 | -0.0147 | -0.0250 to -0.0062 |
| field-orin_tensorrt_int8 | 0.6361 | -0.0160 | -0.0252 to -0.0066 |

The INT8 loss is outside resampling noise on this subset; the FP32 and FP16
differences are not. Do not read the absolute AP intervals in
`summary.json` as confidence intervals: 82 percent of resamples score above
the full-subset AP (median 0.6641 against 0.6521 for the reference), so the
bootstrap of absolute AP is biased upward here. The cause is not established.
The paired differences are what this sweep supports.

## Findings

1. **Ubuntu 24.04's SLURM 23.11.4 cannot run as a user.** auth/slurm needs a
   socket under `/run`. Started as `slurmd-wlm` (the package's binary
   name), slurmd does not recognise itself and segfaults in
   `read_conf_send_stepd` on the first job. Started as `slurmd`, it must
   create cgroups under `system.slice`, which needs root, and 23.11 cannot
   switch cgroups off. SLURM 25.11 can (`CgroupPlugin=disabled`).
2. **SLURM undercounts this CPU.** On the 24-core Core Ultra 9 285K, slurmd
   23.11 with hwloc 2.10.0 detects 6 cores and 25.11.9 detects 8.
   `SlurmdParameters=config_overrides` makes it use the configured 24.
3. **A requeued job waits about two minutes.** 121 s from requeue to
   eligible, then 28 s to the next scheduling pass. A resubmitted task
   started in 2 s.
4. **Python 3.12 changed the last bit of the committed AP.** Two committed
   case study 01 scores were computed on the Orin NX under Python 3.10; the
   same scorer and inputs under 3.12 differ in the last bit (0.652210045358509
   against 0.6522100453585091), because 3.12's float `sum()` is compensated.
   Checked with both interpreters on the workstation. The other six committed
   scores match exactly under 3.12, including the Orin NX FP16 score.

## Not established

- Behaviour on a shared, multi-node or cgroup-enforcing cluster.
- Preemption by another user's job, node failure, or a kill during a
  checkpoint write (the write is atomic by construction; not tested).
- Why the bootstrap of absolute AP is biased upward here.

## Reproduce

```bash
case_studies/09_single_node_slurm/slurm/userspace_slurm.sh install   # munge debs, build SLURM 25.11.9
case_studies/09_single_node_slurm/slurm/userspace_slurm.sh config
case_studies/09_single_node_slurm/slurm/userspace_slurm.sh start
case_studies/09_single_node_slurm/slurm/run_sweep.sh /mnt/backup/slurm-userspace/runs/<new-dir>
.venv/bin/python case_studies/09_single_node_slurm/summarize_sweep.py <dir> \
  /mnt/backup/slurm-userspace/state25/log/jobcomp.log <reference-dir> --out <dir>/timing.json
.venv/bin/python case_studies/09_single_node_slurm/aggregate.py <dir> --out <dir>/summary.json
case_studies/09_single_node_slurm/slurm/userspace_slurm.sh stop
```

The reference run is the same `bootstrap_ap.py` started once per seed
without the scheduler. Sources, builds, the munge key and scheduler state
stay on `/mnt/backup/slurm-userspace`, outside the repository.
