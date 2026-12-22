#!/bin/bash
# SWAG grid, same protocol for every architecture and horizon (family <arch>_swag):
#   20 SGD epochs at a constant step, rank 20, 30 samples, scale 0.5, starting from the tuned
#   checkpoint of the cell (--require_ckpt: a cell without it here is marked SIN_CKPT, not retrained).
#   For each horizon (6, 3, 1 h):
#   1) step search: every step in LRS on seed 42 at both sites. The step with the lowest mean
#      validation daytime CRPS over the two sites is chosen for that architecture and horizon and
#      written to <arch>_swag/selected_lr_h<h>.json. Test metrics play no part in the choice.
#      (A single step chosen at 6 h degraded the MLP at 3 h and 1 h, on validation too, 2026-12-17.)
#   2) grid: the chosen step on seeds 1 and 7 at both sites; the seed-42 run of the search at that
#      step is the seed-42 cell, so it is not repeated.
#   3) MultiSWAG (swag.py --multi): as soon as the three seeds of a cell are done here, their bands
#      are mixed into <arch>_swag/multi_<site>_h<h>_M3_lr<step>. A cell whose seeds ran on two machines
#      is mixed after copying the missing runs' val/test predictions and summary (no .pt) and rerunning.
# Workers share jobs through locks (queue_lib.sh). A job that fails is tried again, up to 3 times per worker.
#   bash scripts/uq/run_swag_grid.sh <worker_id> "<arch> <arch> ..." [python]
cd "$(dirname "$0")/../.." || exit 1
source scripts/uq/queue_lib.sh
W=$1; ARCHS=$2; PY=${3:-.venv/bin/python}
LOCKS=logs/_swag_grid_locks; mkdir -p $LOCKS
declare -A FAILS
LRS="1e-4 3e-4 1e-3 3e-3 1e-2 3e-2"
PROTO="--swa_epochs 20 --rank 20 --n_samples 30 --scale 0.5 --require_ckpt"

is_done() {   # family site H seed lr [preds] ; with "preds", its val/test predictions must be on this machine too
  $PY - "$@" <<'PY'
import glob, json, os, sys
fam, site, H, seed, lr = sys.argv[1:6]
preds = len(sys.argv) > 6
for f in glob.glob(f"runs/{fam}/{site}_H{H}_*_seed{seed}_*/summary.json"):
    s = json.load(open(f))
    d = os.path.dirname(f)
    if "final_val" in s and abs(s["protocol"]["swa_lr"] - float(lr)) < 1e-12 and (
            not preds or all(os.path.isfile(os.path.join(d, n)) for n in ("val_pred.npz", "test_pred.npz"))):
        sys.exit(0)
sys.exit(1)
PY
}

selected_lr() {   # arch h -> prints the chosen step once the search at that horizon is complete
  $PY - "$1" "$2" "$LRS" <<'PY'
import glob, json, sys
arch, h, lrs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split()
crps, runs = {}, {}
for lr in lrs:
    vals = []
    for site in ("elpaso", "uniandes"):
        hit = None
        for f in sorted(glob.glob(f"runs/{arch}_swag/{site}_H{h * 6}_*_seed42_*/summary.json")):
            s = json.load(open(f))
            if "final_val" in s and abs(s["protocol"]["swa_lr"] - float(lr)) < 1e-12:
                hit = (f, s["final_val"]["crps_day"])          # newest run of the step
        if hit is None:
            sys.exit(0)
        runs.setdefault(lr, []).append(hit[0].split("/")[-2]); vals.append(hit[1])
    crps[lr] = sum(vals) / 2
best = min(crps, key=crps.get)
json.dump(dict(rule=f"lowest mean validation daytime CRPS over both sites, {h} h, seed 42",
               mean_val_crps_day=crps, runs=runs, selected=float(best)),
          open(f"runs/{arch}_swag/selected_lr_h{h}.json", "w"), indent=2)
print(best)
PY
}

multi_done() {   # family site h lr
  $PY - "$@" <<'PY'
import glob, json, sys
fam, site, h, lr = sys.argv[1:]
for f in glob.glob(f"runs/{fam}/multi_{site}_h{h}_M3_*/summary.json"):
    if abs(json.load(open(f))["protocol"]["swa_lr"] - float(lr)) < 1e-12:
        sys.exit(0)
sys.exit(1)
PY
}

run_multi() {   # arch site h lr ; mixes once all REPORT_SEEDS are done (CPU only, seconds)
  local arch=$1 site=$2 h=$3 lr=$4 fam=${1}_swag
  multi_done $fam $site $h $lr && return
  # summary.json travels with git, the predictions do not: a seed run on the other machine is not mixable here
  for seed in 42 1 7; do is_done $fam $site $(( h * 6 )) $seed $lr preds || return; done
  echo "=== $(date "+%F %T") w$W multiswag ${fam}_${site}_h${h}_lr${lr}"
  $PY -u scripts/uq/swag.py --arch $arch --site $site --hours_ahead $h --multi \
    --swa_lr $lr --family $fam $PROTO >> logs/swag_multi_${fam}.log 2>&1
}

run_job() {   # family arch site h seed lr ; returns 0 if it ran something
  local fam=$1 arch=$2 site=$3 h=$4 seed=$5 lr=$6 H=$(( $4 * 6 ))
  local job=${fam}_${site}_h${h}_s${seed}_lr${lr}
  is_done $fam $site $H $seed $lr && return 1
  [ -e $LOCKS/$job/SIN_CKPT ] && return 1
  [ "${FAILS[$job]:-0}" -ge 3 ] && return 1
  stop_asked && { echo "=== $(date "+%F %T") w$W se detiene (logs/STOP_QUEUES)"; exit 0; }
  waiting=1
  local args="--arch $arch --site $site --hours_ahead $h --seed $seed --swa_lr $lr --family $fam"
  job_lock $LOCKS/$job "swag.py $args " || return 1
  ram_wait 8000 200 86400 || { job_unlock $LOCKS/$job; return 1; }
  gpu_reserve swag $arch $site $h $seed
  if is_done $fam $site $H $seed $lr; then gpu_release; job_unlock $LOCKS/$job; return 1; fi
  echo "=== $(date "+%F %T") w$W start $job"
  nice -n 5 $PY -u scripts/uq/swag.py $args $PROTO > logs/swag_${job}.log 2>&1
  local rc=$?
  gpu_release
  if grep -q SIN_CKPT logs/swag_${job}.log; then
    touch $LOCKS/$job/SIN_CKPT; echo "=== $(date "+%F %T") w$W $job sin checkpoint aqui"
  elif is_done $fam $site $H $seed $lr; then
    job_unlock $LOCKS/$job; echo "=== $(date "+%F %T") w$W end $job ok"
  else
    FAILS[$job]=$(( ${FAILS[$job]:-0} + 1 ))
    job_unlock $LOCKS/$job; echo "!!! $(date "+%F %T") w$W end $job FALLO rc=$rc, intento ${FAILS[$job]} de 3"
  fi
  return 0
}

while true; do
  did=0; waiting=0
  for arch in $ARCHS; do
    for h in 6 3 1; do
      for lr in $LRS; do for site in elpaso uniandes; do
        run_job ${arch}_swag $arch $site $h 42 $lr && did=1
      done; done
      lr=$(selected_lr $arch $h)
      [ -z "$lr" ] && continue            # search unfinished: another worker has it, or it failed
      for site in elpaso uniandes; do
        for seed in 1 7; do run_job ${arch}_swag $arch $site $h $seed $lr && did=1; done
        run_multi $arch $site $h $lr
      done
    done
  done
  if [ $did = 0 ]; then
    [ $waiting = 1 ] || break
    sleep 600            # what is left belongs to another worker
  fi
done
echo "=== $(date "+%F %T") w$W swag grid done ($ARCHS)${FAILS[*]:+ | con fallos: ${!FAILS[*]}}"
