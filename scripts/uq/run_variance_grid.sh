#!/bin/bash
# Aleatoric + epistemic grid, same protocol for every architecture, {elpaso, uniandes} x {6,3,1} h:
#   1) a variance network (scripts/uq/variance_net.py, defaults) per report seed {42,1,7}, on the
#      cell's canonical tuned model; an existing net is reused only if it was fitted on that model,
#      after the 2026-10-21 change to normalised units, and not as a --debug run;
#   2) once the three nets exist: the deep ensemble of the three members (deep_ensemble.py) and the
#      combined band (combined_uq.py), both inference only.
# A cell whose checkpoints are not on this machine is marked SIN_CKPT and left to the other one.
#   bash scripts/uq/run_variance_grid.sh <worker_id> "<arch> <arch> ..." [python]
cd "$(dirname "$0")/../.." || exit 1
source scripts/uq/queue_lib.sh
W=$1; ARCHS=$2; PY=${3:-.venv/bin/python}
LOCKS=logs/_variance_grid_locks; mkdir -p $LOCKS
declare -A FAILS

status() {   # arch site h -> one line: "<seed>:<ok|no|sinckpt> ... ens:<ok|no> comb:<ok|no>"
  $PY - "$@" <<'PY'
import json, sys
from pathlib import Path
from solar_uq import paths, zoo
arch, site, h = sys.argv[1], sys.argv[2], int(sys.argv[3])
root, out, canon = paths.RUNS / zoo.variance_family(arch), [], {}
for s in (42, 1, 7):
    try:
        c = zoo.canonical_run(arch, site, h, s)
    except SystemExit:
        out.append(f"{s}:sinckpt"); continue
    if c["ckpt"] is None:
        out.append(f"{s}:sinckpt"); continue
    canon[s] = c
    last = None
    for d in sorted(root.iterdir()) if root.exists() else []:
        sj = d / "summary.json"
        if sj.is_file() and (d / "best_variance_model.pt").is_file():
            m = json.loads(sj.read_text())
            if m.get("site") == site and m.get("seed") == s and float(m.get("horizon_hours", -1)) == h:
                last = (d, m)
    ok = (last is not None and int(last[0].name.split("_")[-2]) >= 20261021
          and not (last[1].get("protocol") or {}).get("debug")
          and paths.resolve(last[1]["source_mean_ckpt"]).resolve() == Path(c["ckpt"]).resolve())
    out.append(f"{s}:{'ok' if ok else 'no'}")
def fresh(fam):
    for d in (paths.RUNS / fam).glob(f"{site}_H{h * 6}_*_{arch}_v2_M3/summary.json"):
        m = json.loads(d.read_text())
        runs = m.get("member_runs") or {}
        ck = (m.get("ensemble") or {}).get("member_ckpts") or []
        want = {str(s): c["run_dir"].name for s, c in canon.items()}
        if len(canon) == 3 and (runs == want or sorted(Path(x).parent.name for x in ck) == sorted(want.values())):
            if fam.endswith("combined_uq"):     # and newer than every variance net it should use
                vn = [d2.stat().st_mtime for d2 in (paths.RUNS / zoo.variance_family(arch)).glob(f"{site}_H{h * 6}_*/summary.json")]
                return d.stat().st_mtime > max(vn, default=0)
            return True
    return False
out.append(f"ens:{'ok' if fresh(f'{arch}_deep_ensemble') else 'no'}")
out.append(f"comb:{'ok' if fresh(f'{arch}_combined_uq') else 'no'}")
print(" ".join(out))
PY
}

while true; do
  pending=0; did=0
  for arch in $ARCHS; do
   for h in 6 3 1; do
    for site in elpaso uniandes; do
     stop_asked && { echo "=== $(date "+%F %T") w$W se detiene (logs/STOP_QUEUES)"; exit 0; }
     st=$(status $arch $site $h) || { echo "!!! estado $arch $site h$h"; continue; }
     case "$st" in *sinckpt*) continue;; esac
     for seed in 42 1 7; do
      case "$st" in *"$seed:ok"*) continue;; esac
      job=${arch}_${site}_h${h}_s${seed}
      [ "${FAILS[$job]:-0}" -ge 3 ] && continue
      pending=1
      A="--arch $arch --site $site --hours_ahead $h --seed $seed"
      job_lock $LOCKS/$job "variance_net.py $A" || continue
      ram_wait 8000 200 86400 || { job_unlock $LOCKS/$job; continue; }
      gpu_reserve ticket $arch $site $h $seed          # same footprint as training the model
      case "$(status $arch $site $h)" in *"$seed:ok"*) ;; *)
        did=1; echo "=== $(date "+%F %T") w$W start vnet $job"
        nice -n 5 $PY -u scripts/uq/variance_net.py $A >> logs/variance_${job}.log 2>&1; rc=$?
        case "$(status $arch $site $h)" in *"$seed:ok"*) echo "=== $(date "+%F %T") w$W end vnet $job ok";; *)
          FAILS[$job]=$(( ${FAILS[$job]:-0} + 1 )); echo "!!! $(date "+%F %T") w$W vnet $job rc=$rc, intento ${FAILS[$job]} de 3";; esac;;
      esac
      gpu_release; job_unlock $LOCKS/$job
     done
     st=$(status $arch $site $h)
     [ "$(echo $st | grep -o ':ok' | wc -l)" -ge 3 ] || continue      # the three nets first
     cell=${arch}_${site}_h${h}
     for step in ens:deep_ensemble comb:combined_uq; do
       case "$st" in *"${step%%:*}:ok"*) continue;; esac
       [ "${FAILS[$cell$step]:-0}" -ge 3 ] && continue
       pending=1
       job_lock $LOCKS/${cell}_${step%%:*} "${step#*:}.py --arch $arch --site $site --hours_ahead $h" || continue
       gpu_reserve swag $arch $site $h 42
       did=1; echo "=== $(date "+%F %T") w$W start ${step#*:} $cell"
       $PY -u scripts/uq/${step#*:}.py --arch $arch --site $site --hours_ahead $h >> logs/${step#*:}_${cell}.log 2>&1 \
         || { FAILS[$cell$step]=$(( ${FAILS[$cell$step]:-0} + 1 )); echo "!!! $(date "+%F %T") w$W ${step#*:} $cell fallo"; }
       gpu_release; job_unlock $LOCKS/${cell}_${step%%:*}
     done
    done
   done
  done
  [ $pending = 0 ] && break
  [ $did = 0 ] && sleep 600
done
echo "=== $(date "+%F %T") w$W variance grid done ($ARCHS)${FAILS[*]:+ | con fallos: ${!FAILS[*]}}"
