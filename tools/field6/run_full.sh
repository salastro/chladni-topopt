#!/usr/bin/env bash
# Run one full-resolution job at a time across every agent and shell.
#
#   tools/field6/run_full.sh <log-name> <python args...>
#
# Takes an exclusive flock on /tmp/.../field6_full.lock, waits for any other
# full run to finish, then runs the project's Python with all cores.  The log
# goes to logs/<log-name>.log; the queue is visible in logs/full_queue.txt.
# Quick (--quick) previews do not need this wrapper; run them with
# OMP_NUM_THREADS=2.
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
PY=/home/salastro/Documents/Research/eigenmodes/code/.venv-nix/bin/python
LOCK="${FIELD6_LOCK:-/tmp/claude-1000/field6_full.lock}"
mkdir -p "$(dirname "$LOCK")" "$here/logs"
name="$1"; shift
log="$here/logs/$name.log"
echo "$(date +%T) queued   $name" >> "$here/logs/full_queue.txt"
exec 9>"$LOCK"
flock 9
echo "$(date +%T) started  $name" >> "$here/logs/full_queue.txt"
cd "$here"
set +e
OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 "$PY" "$@" > "$log" 2>&1
status=$?
echo "$(date +%T) finished $name (exit $status)" >> "$here/logs/full_queue.txt"
exit $status
