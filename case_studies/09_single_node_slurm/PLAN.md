# Case study 09 plan: seeded evaluation sweeps as job arrays on single-node SLURM

Written 2026-11-28, before any job ran. Case study 08 is reserved for the
Newton and Warp study.

## Question

Can the repository's evaluation work run the way it would on a shared HPC
cluster: one seed per array task, checkpointed, and resumed after a job is
killed, with the same answer as a run that was never interrupted?

This is **single-node SLURM** on the rtx-5090-workstation. It is not a shared
cluster: one node, one user, no other tenants, no accounting database.

## Workload

A paired bootstrap of the case study 01 detector accuracy. Each array task
takes one seed, draws resamples of the 500 val2017 images with replacement,
and scores every saved prediction set (eight board, runtime and precision
variants) on the same resample with the repository's own scorer
(`bench2field.accuracy.evaluate`, AP at IoU 0.5). The resample for index `i`
of seed `s` depends only on `(s, i)`, so a resumed task draws the same
resamples as an uninterrupted one. CPU only.

## Fixed before running

| Item | Value |
|---|---|
| Seeds | 0 to 7, one per array task |
| Resamples per task | 200 |
| Checkpoint | every 10 resamples, written atomically |
| Kill tests | (1) `scontrol requeue` of a running task; (2) `kill -9` of a task's Python process, then the task resubmitted |
| Pass, resume | the resumed task's per-resample AP values equal, bit for bit, those of an uninterrupted run of the same seed |
| Pass, scorer | resample-free score of each variant equals the committed `accuracy_ap_iou0.5.json` value |
| Recorded | queue wait (submit to start), run time (start to end), time from kill to resumed start, work lost to the kill (resamples redone) |

No time budget is set; the times are recorded, not judged.
