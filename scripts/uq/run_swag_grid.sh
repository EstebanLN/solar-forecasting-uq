#!/bin/bash
# SWAG grid (author, 2026-12-16), same protocol for every architecture:
#   20 SGD epochs at a constant step, rank 20, 30 samples, scale 0.5, starting from the tuned
#   checkpoint of the cell (--require_ckpt: a cell without it here is marked SIN_CKPT, not retrained).
#   1) step search: steps LRS at 6 h, seed 42, both sites (family <arch>_swag_lrsweep);
#      the step with the lowest mean validation daytime CRPS is written to selected_lr.json.
#   2) grid: that step on {elpaso, uniandes} x {6,3,1} h x {42,1,7} (family <arch>_swag).
#   3) MultiSWAG (swag.py --multi): as soon as the three seeds of a cell are done here, their bands
#      are mixed into <arch>_swag/multi_<site>_h<h>_M3_lr<step>. A cell whose seeds ran on two machines
#      is mixed after copying the missing runs' val/test predictions and summary (no .pt) and rerunning.
# Workers share jobs through atomic mkdir locks.
#   bash scripts/uq/run_swag_grid.sh <worker_id> "<arch> <arch> ..." [python]
cd "$(dirname "$0")/../.." || exit 1
source scripts/uq/ram_guard.sh
W=$1; ARCHS=$2; PY=${3:-.venv/bin/python}
LOCKS=logs/_swag_grid_locks; mkdir -p $LOCKS
LRS="3e-4 1e-3 3e-3 1e-2 3e-2"
PROTO="--swa_epochs 20 --rank 20 --n_samples 30 --scale 0.5 --require_ckpt"

is_done() {   # family site H seed lr
  $PY - "$@" <<'PY'
import glob, json, sys
fam, site, H, seed, lr = sys.argv[1:]
for f in glob.glob(f"runs/{fam}/{site}_H{H}_*_seed{seed}_*/summary.json"):
    s = json.load(open(f))
    if "final_val" in s and abs(s["protocol"]["swa_lr"] - float(lr)) < 1e-12:
        sys.exit(0)
sys.exit(1)
PY
}

selected_lr() {   # arch -> prints the chosen step once the search is complete
  $PY - "$1" "$LRS" <<'PY'
import glob, json, sys
arch, lrs = sys.argv[1], sys.argv[2].split()
crps = {}
for lr in lrs:
    vals = []
    for site in ("elpaso", "uniandes"):
        for f in glob.glob(f"runs/{arch}_swag_lrsweep/{site}_H36_*_seed42_*/summary.json"):
            s = json.load(open(f))
            if "final_val" in s and abs(s["protocol"]["swa_lr"] - float(lr)) < 1e-12:
                vals.append(s["final_val"]["crps_day"]); break
    if len(vals) < 2:
        sys.exit(0)
    crps[lr] = sum(vals) / 2
best = min(crps, key=crps.get)
json.dump(dict(rule="lowest mean validation daytime CRPS over both sites, 6 h, seed 42",
               mean_val_crps_day=crps, selected=float(best)),
          open(f"runs/{arch}_swag_lrsweep/selected_lr.json", "w"), indent=2)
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
  for seed in 42 1 7; do is_done $fam $site $(( h * 6 )) $seed $lr || return; done
  echo "=== $(date "+%F %T") w$W multiswag ${fam}_${site}_h${h}_lr${lr}"
  $PY -u scripts/uq/swag.py --arch $arch --site $site --hours_ahead $h --multi \
    --swa_lr $lr --family $fam $PROTO >> logs/swag_multi_${fam}.log 2>&1
}

run_job() {   # family arch site h seed lr ; returns 0 if it ran something
  local fam=$1 arch=$2 site=$3 h=$4 seed=$5 lr=$6 H=$(( $4 * 6 ))
  local job=${fam}_${site}_h${h}_s${seed}_lr${lr}
  is_done $fam $site $H $seed $lr && return 1
  [ -e $LOCKS/$job/SIN_CKPT ] && return 1
  mkdir $LOCKS/$job 2>/dev/null || return 1
  ram_wait 8000 200 86400 || { rmdir $LOCKS/$job; return 1; }
  gpu_wait 3000 604800 || { rmdir $LOCKS/$job; return 1; }
  echo "=== $(date "+%F %T") w$W start $job"
  nice -n 5 $PY -u scripts/uq/swag.py --arch $arch --site $site --hours_ahead $h --seed $seed \
    --swa_lr $lr --family $fam $PROTO > logs/swag_${job}.log 2>&1
  local rc=$?
  if grep -q SIN_CKPT logs/swag_${job}.log; then
    touch $LOCKS/$job/SIN_CKPT; echo "=== $(date "+%F %T") w$W $job sin checkpoint aqui"
  elif is_done $fam $site $H $seed $lr; then
    rmdir $LOCKS/$job; echo "=== $(date "+%F %T") w$W end $job ok"
  else
    rmdir $LOCKS/$job; echo "=== $(date "+%F %T") w$W end $job FALLO rc=$rc (se reintenta)"
  fi
  return 0
}

while true; do
  did=0; waiting=0
  for arch in $ARCHS; do
    for lr in $LRS; do for site in elpaso uniandes; do
      run_job ${arch}_swag_lrsweep $arch $site 6 42 $lr && did=1
    done; done
    lr=$(selected_lr $arch)
    if [ -z "$lr" ]; then waiting=1; continue; fi
    for h in 6 3 1; do for site in elpaso uniandes; do for seed in 42 1 7; do
      run_job ${arch}_swag $arch $site $h $seed $lr && did=1
    done; run_multi $arch $site $h $lr; done; done
  done
  if [ $did = 0 ]; then
    [ $waiting = 1 ] || ls -d $LOCKS/*/ 2>/dev/null | while read d; do [ -e $d/SIN_CKPT ] || echo x; done | grep -q x || break
    sleep 1800
  fi
done
echo "=== $(date "+%F %T") w$W swag grid done ($ARCHS)"
