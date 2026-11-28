# Case study 09 friction log

In the order it happened, 2026-11-28, rtx-5090-workstation.

1. **No root.** `sudo` needs a password in this session, so the scheduler had
   to run in user space. Ubuntu 24.04's SLURM 23.11.4 packages were fetched
   with `apt-get download` and unpacked with `dpkg -x`.
2. **auth/slurm needs `/run`.** 23.11's auth/slurm clients talk to a socket at
   a fixed path under `/run` (`/run/slurm/sack.socket`, `/run/slurmctld/...`),
   which a user cannot create. Fix: munge, also run as the user, on its own
   socket (`AuthInfo=socket=...`).
3. **slurmd saw 6 of 24 cores** and drained the node. Fix:
   `SlurmdParameters=config_overrides`. 25.11.9 later saw 8.
4. **slurmd segfaulted on the first job** (backtrace: `read_conf_send_stepd`
   in `libslurmfull.so`). SLURM decides which daemon it is from its program
   name, and the package's binary is `slurmd-wlm`, normally reached through
   an alternatives link named `slurmd`. Started under the package name,
   slurmd never builds the configuration it hands to slurmstepd.
5. **Started as `slurmd`, it needs root for cgroups.** cgroup/v2 must create
   `/sys/fs/cgroup/system.slice/<node>_slurmstepd.scope`, also from a
   delegated systemd user scope. 23.11 has no setting to switch cgroups off.
6. **Built SLURM 25.11.9 from source** (owner's decision) into
   `/mnt/backup/slurm-userspace`, with `CgroupPlugin=disabled`. configure
   looks for `<dir>/lib/libmunge.so`, not Ubuntu's multiarch directory, so the
   munge header and library are copied into a small prefix first.
7. **Restart race.** `stop` sent SIGTERM and returned; the next `start` found
   the controller port still bound and slurmctld exited. Fix: `stop` waits
   for each daemon to exit.
8. **Default job memory was the whole node** (16,000 MB), so only one task
   could run at a time. Fix: `DefMemPerCPU=1500` and `--mem=1500M` in the
   batch script.
9. **Driver exited at its first check.** Under `set -o pipefail`, `ls` with
   no match fails the pipeline. The array kept running without the driver.
10. **A second array was submitted into the same directory** while fixing
    item 9, so two tasks per seed shared checkpoint files. Both arrays were
    cancelled and that run set aside (not used); the sweep was rerun in a
    fresh directory. The driver now refuses a directory that already holds a
    sweep.
11. **Python version changed a committed score's last bit** (see README,
    finding 4). Found while checking that the resampler reproduces the
    committed scores.
