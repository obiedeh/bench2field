#!/usr/bin/env bash
# Single-node SLURM in user space: no root, no system services, nothing in /etc.
#
# SLURM 25.11.9 is built from SchedMD's source into $B2F_SLURM_PREFIX, and
# munge comes from Ubuntu 24.04's packages, fetched with `apt-get download`
# and unpacked with `dpkg -x`. munged, slurmctld and slurmd then run as the
# calling user with a generated slurm.conf, munge on its own socket
# (AuthInfo=socket=...), proctrack/linuxproc, CgroupPlugin=disabled, no CPU
# binding, and job completion records in a text file. One node, one user:
# a scheduler on one workstation, not a shared cluster.
#
# Why not Ubuntu's own SLURM 23.11.4 packages: run as a user, auth/slurm needs
# a socket under /run, started under its package name slurmd-wlm the daemon
# does not know it is slurmd and segfaults on the first job, and started as
# slurmd it must create cgroups under system.slice, which needs root. 23.11
# has no way to switch cgroups off; 25.11 has CgroupPlugin=disabled.
#
#   userspace_slurm.sh install   fetch munge, build and install SLURM
#   userspace_slurm.sh config    write slurm.conf, cgroup.conf and the munge key
#   userspace_slurm.sh start     start munged, slurmctld and slurmd
#   userspace_slurm.sh stop      stop all three and wait for them to exit
#   userspace_slurm.sh env       print the exports a shell needs to use sbatch etc.
#
# Settings (environment):
#   B2F_SLURM_PREFIX  where sources, builds and state live (default /mnt/backup/slurm-userspace)
#   B2F_SLURM_NODE    node name in the config (default b2f-node)
#   B2F_SLURM_CPUS    CPUs offered to jobs (default: nproc)
#   B2F_SLURM_MEM_MB  memory offered to jobs in MB (default 16000)
set -euo pipefail

VERSION=25.11.9
TARBALL_SHA256=d238138c6c029045f3764b75f142171266992d07f47970e089fae386b1031cdb
PREFIX="${B2F_SLURM_PREFIX:-/mnt/backup/slurm-userspace}"
NODE="${B2F_SLURM_NODE:-b2f-node}"
CPUS="${B2F_SLURM_CPUS:-$(nproc)}"
MEM_MB="${B2F_SLURM_MEM_MB:-16000}"
DEBROOT="$PREFIX/root"                # unpacked munge packages
SLURM="$PREFIX/slurm-$VERSION"        # installed SLURM
STATE="$PREFIX/state25"
MUNGE_LIB="$DEBROOT/usr/lib/x86_64-linux-gnu"

exports() {
  echo "export SLURM_CONF=$STATE/etc/slurm.conf"
  echo "export PATH=$SLURM/bin:\$PATH"
}

case "${1:-}" in
  install)
    mkdir -p "$PREFIX"/{debs,src,munge-dev/include,munge-dev/lib} "$DEBROOT"
    (cd "$PREFIX/debs" && apt-get download munge libmunge2 libmunge-dev)
    for deb in "$PREFIX"/debs/*munge*.deb; do dpkg -x "$deb" "$DEBROOT"; done
    # configure looks for <dir>/lib/libmunge.so, not the multiarch directory
    cp "$DEBROOT/usr/include/munge.h" "$PREFIX/munge-dev/include/"
    cp -P "$MUNGE_LIB"/libmunge.so* "$PREFIX/munge-dev/lib/"
    cd "$PREFIX/src"
    [ -f "slurm-$VERSION.tar.bz2" ] || curl -sSfLO "https://download.schedmd.com/slurm/slurm-$VERSION.tar.bz2"
    echo "$TARBALL_SHA256  slurm-$VERSION.tar.bz2" | sha256sum -c -
    mkdir -p x && tar -xjf "slurm-$VERSION.tar.bz2" -C x
    cd "x/slurm-$VERSION"
    ./configure --prefix="$SLURM" --sysconfdir="$STATE/etc" \
      --with-munge="$PREFIX/munge-dev" --disable-debug > "$PREFIX/src/configure.log" 2>&1
    make -j"$(nproc)" > "$PREFIX/src/make.log" 2>&1
    make install > "$PREFIX/src/install.log" 2>&1
    echo "installed SLURM $VERSION into $SLURM"
    ;;
  config)
    mkdir -p "$STATE"/{etc,ctld,spool,log,run,munge}
    chmod 700 "$STATE/munge"
    if [ ! -f "$STATE/munge/munge.key" ]; then
      LD_LIBRARY_PATH="$MUNGE_LIB" "$DEBROOT/usr/sbin/mungekey" --create --keyfile="$STATE/munge/munge.key"
      chmod 600 "$STATE/munge/munge.key"
    fi
    host="$(hostname -s)"
    user="$(id -un)"
    echo "CgroupPlugin=disabled" > "$STATE/etc/cgroup.conf"
    cat > "$STATE/etc/slurm.conf" <<EOF
ClusterName=b2f-single-node
SlurmctldHost=$host(127.0.0.1)
SlurmUser=$user
SlurmdUser=$user
SlurmctldPort=16817
SlurmdPort=16818
AuthType=auth/munge
CredType=cred/munge
AuthInfo=socket=$STATE/munge/munge.socket
StateSaveLocation=$STATE/ctld
SlurmdSpoolDir=$STATE/spool/%n
SlurmctldPidFile=$STATE/run/slurmctld.pid
SlurmdPidFile=$STATE/run/slurmd-%n.pid
SlurmctldLogFile=$STATE/log/slurmctld.log
SlurmdLogFile=$STATE/log/slurmd-%n.log
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SlurmdParameters=config_overrides
JobAcctGatherType=jobacct_gather/linux
AccountingStorageType=accounting_storage/none
JobCompType=jobcomp/filetxt
JobCompLoc=$STATE/log/jobcomp.log
SchedulerType=sched/backfill
SelectType=select/cons_tres
SelectTypeParameters=CR_Core_Memory
DefMemPerCPU=1500
ReturnToService=2
JobRequeue=1
MinJobAge=600
MpiDefault=none
NodeName=$NODE NodeHostname=$host NodeAddr=127.0.0.1 CPUs=$CPUS RealMemory=$MEM_MB State=UNKNOWN
PartitionName=eval Nodes=$NODE Default=YES MaxTime=INFINITE State=UP
EOF
    echo "wrote $STATE/etc/slurm.conf"
    ;;
  start)
    eval "$(exports)"
    LD_LIBRARY_PATH="$MUNGE_LIB" "$DEBROOT/usr/sbin/munged" --force \
      --key-file="$STATE/munge/munge.key" --socket="$STATE/munge/munge.socket" \
      --pid-file="$STATE/run/munged.pid" --log-file="$STATE/log/munged.log" \
      --seed-file="$STATE/munge/munged.seed"
    "$SLURM/sbin/slurmctld"
    "$SLURM/sbin/slurmd" -N "$NODE"
    sleep 2
    sinfo
    ;;
  stop)
    for pid in "$STATE"/run/slurmd-*.pid "$STATE/run/slurmctld.pid" "$STATE/run/munged.pid"; do
      [ -f "$pid" ] || continue
      p="$(cat "$pid")"
      kill "$p" 2>/dev/null || continue
      for _ in $(seq 30); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
    done
    ;;
  env)
    exports
    ;;
  *)
    sed -n '2,29p' "$0"; exit 2
    ;;
esac
