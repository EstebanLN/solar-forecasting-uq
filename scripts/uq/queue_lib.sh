#!/usr/bin/env bash
# Job locks and GPU-memory reservations shared by the grid runners (run_lottery_grid.sh,
# run_swag_grid.sh). Source it from the repository root:
#     source scripts/uq/queue_lib.sh
#
#   job_lock <dir> <command pattern>   take the job; 1 if a live worker has it
#   job_unlock <dir>                   release it
#   gpu_reserve <tool> <arch> <site> <h> <seed>   block until the job's VRAM fits, then reserve it
#   gpu_release                        drop this worker's reservation
#   stop_asked                         0 if logs/STOP_QUEUES was touched after this worker started: it ends
#                                      after the current job, and workers started later ignore that touch
source scripts/uq/ram_guard.sh
VRAM_TABLE=${VRAM_TABLE:-logs/_vram_need.tsv}      # tool arch site h seed peak_MB, measured per cell
LEDGER=${LEDGER:-logs/_gpu_ledger}; mkdir -p $LEDGER
QUEUE_T0=$(date +%s)
# Memory freed by a job goes back to the card instead of staying as fragmented cache in the process.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

stop_asked() { [ -e logs/STOP_QUEUES ] && [ "$(stat -c %Y logs/STOP_QUEUES)" -ge "$QUEUE_T0" ]; }

# A lock belongs to the worker whose pid it holds. It is taken over only when that worker is dead AND
# no process runs the job: a worker can hold a lock for hours while it waits for memory.
job_lock() {
  local dir=$1 pattern=$2 owner
  if mkdir "$dir" 2>/dev/null; then echo $$ > "$dir/pid"; return 0; fi
  owner=$(cat "$dir/pid" 2>/dev/null)
  [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null && return 1
  pgrep -f -- "$pattern" >/dev/null && return 1
  [ -z "$owner" ] && [ -z "$(find "$dir" -maxdepth 0 -mmin +2)" ] && return 1    # being created right now
  echo "=== $(date "+%F %T") candado huerfano $(basename "$dir"): lo tomo"
  echo $$ > "$dir/pid"
}
job_unlock() { rm -f "$1/pid"; rmdir "$1" 2>/dev/null; }

vram_peak() { awk -v k="$1 $2 $3 $4 $5" '$1" "$2" "$3" "$4" "$5 == k {print $6}' "$VRAM_TABLE" 2>/dev/null | tail -1; }
vram_need() {   # tool arch site h seed -> MB: measured peak + CUDA context and slack; default if not measured
  local mb
  mb=$(vram_peak "$@")
  # A variance net holds the frozen mean model and a trainable copy: twice the training footprint
  # (graphsage elpaso h6 s42, 2026-12-20: ticket peak 4414 MB, variance net 8286 MB).
  if [ -z "$mb" ] && [ "$1" = vnet ]; then mb=$(vram_peak ticket "$2" "$3" "$4" "$5"); [ -n "$mb" ] && mb=$(( 2 * mb )); fi
  if [ -n "$mb" ]; then echo $(( mb + mb / 5 + 500 )); else echo "${VRAM_DEFAULT:-4000}"; fi
}

gpu_tree_mb() {   # pid -> MB the card reports for that process and its descendants
  local p mb=0
  for p in $1 $(pgrep -P "$1"); do
    [ "$p" = "$1" ] || { mb=$(( mb + $(gpu_tree_mb "$p") )); continue; }
    mb=$(( mb + $(awk -F', *' -v p="$p" '$1 == p {s += $2} END {print s + 0}' <<< "$GPU_APPS") ))
  done
  echo $mb
}

# nvidia-smi only shows what running jobs have already allocated, so two jobs started together can both
# see room for their peaks. Each job therefore reserves its measured peak, and one starts only if the
# reservations of live workers plus its own fit the card and that much is free now. A live job counts
# for what it reserved or what it uses, whichever is larger, so one that outgrew its measured peak does
# not let others in. The flock is held while waiting, so a large job is not overtaken forever by small ones.
gpu_reserve() {
  local need total held f pid mb used said=0
  need=$(vram_need "$@")
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  case "$total" in ''|*[!0-9]*) return 0;; esac
  [ "$need" -gt $(( total - 700 )) ] && need=$(( total - 700 ))
  {
    flock 9
    while true; do
      held=0
      GPU_APPS=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
      for f in $LEDGER/*; do
        [ -f "$f" ] || continue
        read -r pid mb < "$f"
        if [ "$pid" = $$ ] || ! kill -0 "$pid" 2>/dev/null; then rm -f "$f"; continue; fi
        used=$(gpu_tree_mb "$pid"); [ "$used" -gt "$mb" ] && mb=$used
        held=$(( held + mb ))
      done
      [ $(( held + need )) -le $(( total - 500 )) ] && gpu_ok "$need" && break
      [ $said = 0 ] && echo "[gpu] $*: espera ${need} MB (reservados ${held} de ${total})" >&2
      said=1; sleep 60
    done
    echo "$$ $need" > "$LEDGER/$$"
  } 9> "$LEDGER.lock"
  echo "[gpu] $*: ${need} MB reservados, ${held} de otros" >&2
}
gpu_release() { rm -f "$LEDGER/$$"; }
