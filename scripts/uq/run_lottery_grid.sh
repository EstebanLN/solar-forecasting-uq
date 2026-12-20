#!/bin/bash
# Lottery-ticket grid (author, 2026-12-16), same protocol for every architecture: satellite bands
# standardised in front of the model (--input_std), 10 rounds removing 20 % of the survivors,
# 1 attempt per round, {elpaso, uniandes} x {6,3,1} h x seeds {42,1,7}.
#   bash scripts/uq/run_lottery_grid.sh <worker_id> "<arch> <arch> ..." [python]
# Workers on this machine share the job list through locks (queue_lib.sh). A cell is skipped when its
# summary has 11 rounds; a cell interrupted after >= 1 round is resumed from its last round
# (--resume_from/--resume_round) instead of restarted, and the partial directory is moved to
# _killed_partial/. A cell that fails is tried again on the next pass, up to 3 times per worker; the
# worker ends when every cell is complete or out of attempts.
cd "$(dirname "$0")/../.." || exit 1
source scripts/uq/queue_lib.sh
W=$1; ARCHS=$2; PY=${3:-.venv/bin/python}
LOCKS=logs/_lottery_grid_locks; mkdir -p $LOCKS
declare -A FAILS
rounds_of() { python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))[\"rounds\"]))" "$1" 2>/dev/null || echo 0; }
best_dir() {    # arch site H seed -> "<rounds> <dir>" of the most advanced run of the cell
  local b=0 bd=""
  for s in runs/$1_lottery_inputstd/$2_H$3_*_seed$4_*/summary.json; do
    [ -f "$s" ] || continue; n=$(rounds_of "$s"); [ "$n" -ge "$b" ] && { b=$n; bd=$(dirname "$s"); }
  done; echo "$b $bd"
}
while true; do
 pending=0; did=0
 for arch in $ARCHS; do
  for h in 6 3 1; do
   for site in elpaso uniandes; do
    for seed in 42 1 7; do
     stop_asked && { echo "=== $(date "+%F %T") w$W se detiene (logs/STOP_QUEUES)"; exit 0; }
     H=$((h*6)); job=${arch}_${site}_h${h}_s${seed}
     ARGS="--arch $arch --site $site --hours_ahead $h --seed $seed --input_std"
     read n dir <<< "$(best_dir $arch $site $H $seed)"
     [ "$n" -ge 11 ] && continue
     [ "${FAILS[$job]:-0}" -ge 3 ] && continue
     pending=1
     job_lock $LOCKS/$job "lottery_ticket.py $ARGS" || continue
     ram_wait 8000 200 86400 || { job_unlock $LOCKS/$job; continue; }
     gpu_reserve ticket $arch $site $h $seed
     read n dir <<< "$(best_dir $arch $site $H $seed)"        # it may have finished while waiting
     if [ "$n" -lt 11 ]; then
       did=1
       RES=""; [ "$n" -ge 1 ] && RES="--resume_from $dir --resume_round $n"
       NW=""; [ $arch = mlp ] && NW="--num_workers 0"
       echo "=== $(date "+%F %T") w$W start $job ${RES:+(retoma ronda $n de $(basename $dir))}"
       nice -n 5 $PY -u scripts/uq/lottery_ticket.py $ARGS --rounds 10 $NW $RES >> logs/lottery_std_${job}.log 2>&1
       rc=$?; read m mdir <<< "$(best_dir $arch $site $H $seed)"
       echo "=== $(date "+%F %T") w$W end $job rc=$rc rondas=$m"
       if [ "$m" -ge 11 ]; then
         [ -n "$RES" ] && { mkdir -p runs/${arch}_lottery_inputstd/_killed_partial; mv "$dir" runs/${arch}_lottery_inputstd/_killed_partial/; }
       else
         FAILS[$job]=$(( ${FAILS[$job]:-0} + 1 ))
         echo "!!! $(date "+%F %T") w$W $job incompleto, intento ${FAILS[$job]} de 3"
       fi
     fi
     gpu_release; job_unlock $LOCKS/$job
    done
   done
  done
 done
 [ $pending = 0 ] && break
 [ $did = 0 ] && sleep 600        # what is left belongs to another worker
done
echo "=== $(date "+%F %T") w$W lottery grid done ($ARCHS)${FAILS[*]:+ | con fallos: ${!FAILS[*]}}"
