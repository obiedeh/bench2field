#!/usr/bin/env bash
# The case study 09 sweep: seeds 0-7 as one job array, with two kill tests.
#
#   1. Task 2 is requeued with `scontrol requeue` once its checkpoint holds
#      at least KILL_AT resamples. SLURM kills it and puts it back in the queue
#      (--requeue in the batch script); it resumes from the checkpoint.
#   2. Task 5's Python process gets SIGKILL once its checkpoint holds at
#      least KILL_AT resamples. The task fails; this script resubmits seed 5
#      as a one-task array and it resumes from the checkpoint.
#
# Every event is appended to $OUT/driver.jsonl with a UTC timestamp. SLURM's
# own submit, start and end times are in the jobcomp log.
#
#   run_sweep.sh <out-dir>
set -euo pipefail
OUT="${1:?usage: run_sweep.sh <out-dir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
KILL_AT="${KILL_AT:-60}"
RESAMPLES="${B2F_RESAMPLES:-200}"
eval "$("$HERE/userspace_slurm.sh" env)"
mkdir -p "$OUT"
cd "$OUT"
if [ -e driver.jsonl ]; then  # never mix two sweeps in one directory
  echo "$OUT already holds a sweep; use a new directory" >&2; exit 1
fi

log() { printf '{"utc": "%s", "event": "%s"%s}\n' "$(date -u +%FT%T.%3NZ)" "$1" "${2:+, $2}" >> driver.jsonl; }
done_in() {  # resamples in seed $1's checkpoint (0 if none yet)
  python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['ap']))" "seed_$1.checkpoint.json" 2>/dev/null || echo 0
}
state_of() { squeue -h -j "$1" -o %T 2>/dev/null | head -1; }

export B2F_REPO="$REPO" B2F_OUT="$OUT" B2F_RESAMPLES="$RESAMPLES"
array=$(sbatch --parsable --array=0-7 --export=ALL "$HERE/bootstrap_array.sbatch")
log submit "\"array_job\": $array, \"tasks\": \"0-7\""

requeued=0; killed=0; resubmitted=""
while :; do
  if [ $requeued = 0 ] && [ "$(done_in 2)" -ge "$KILL_AT" ]; then
    log requeue_task2 "\"checkpointed\": $(done_in 2)"
    scontrol requeue "${array}_2"
    requeued=1
  fi
  if [ $killed = 0 ] && [ "$(done_in 5)" -ge "$KILL_AT" ]; then
    pid=$(pgrep -f -- "bootstrap_ap.py --seed 5 .*--out-dir $OUT" | head -1)
    log kill9_task5 "\"checkpointed\": $(done_in 5), \"pid\": $pid"
    kill -9 "$pid"
    killed=1
  fi
  if [ $killed = 1 ] && [ -z "$resubmitted" ] && [ -z "$(state_of "${array}_5")" ]; then
    resubmitted=$(sbatch --parsable --array=5 --export=ALL "$HERE/bootstrap_array.sbatch")
    log resubmit_task5 "\"array_job\": $resubmitted"
  fi
  finished=$(find . -maxdepth 1 -name 'seed_?.json' | wc -l)
  [ "$finished" -ge 8 ] && break
  sleep 1
done
log all_finished
