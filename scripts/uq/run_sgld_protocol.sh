#!/usr/bin/env bash
# The SGLD protocol, in one place, so every replication is symmetric.
#
#   bash scripts/uq/run_sgld_protocol.sh <arch> <site> <hours> <seed> [ticket_round]
#   LORA_RANK=8 bash scripts/uq/run_sgld_protocol.sh <arch> <site> <hours> <seed>
#
# Every architecture, site, horizon and seed is sampled with the SAME settings
# below. A ticket round selects a lottery-ticket subnetwork from
# scripts/uq/lottery_ticket.py; all architectures are pruned on the same schedule (20 %
# of survivors per round), so a given round is the same fraction of weights for
# every architecture (round 9 = 13.4 %). Without a round the dense tuned model is
# sampled.
#
# Fixed on 2026-11-12: four chains of 2500 epochs with a 500-epoch burn-in, the
# length the advisor asked for and the one the FlatMLP runs of 2026-11-10/11
# already used, so those stay comparable. (Not on this protocol: the dense ResNet run of
# 2026-10-29 used 500 epochs, and the dense GraphSAGE run of 2026-10-06 had the right
# length but a mis-scaled likelihood; see solar_uq.known_defects.)
#
# Chains run as separate processes (sgld_multichain.py --chain_only) sharing one run
# directory, each admitted when there is VRAM, and are combined at the end
# (sgld_multichain.py --combine). Sequentially a fusion model would take about 17 days.
#
# LoRA (advisor, 2026-11-25): with LORA_RANK set, the warm-started model (dense, or
# the ticket if a round is given) is frozen and SGLD samples only rank-r adapters on
# its last two Linear layers (the prediction head). Same chains, epochs, step sizes
# and prior as every other run, so the comparison isolates what is sampled.
#
# CHAIN_DATA_ORDER=1 gives every chain its own minibatch order (tag _indep). Without it
# all chains see the same shuffles, which correlates them (found 2026-11-26).
#
# INPUT_STD=1 takes the ticket from runs/<arch>_lottery_inputstd/ (lottery_ticket.py
# --input_std: satellite bands standardised in front of the model; tag _inputstd).
# For a dense LoRA run on that model use ticket round 0 (the dense, unpruned network).
#
# PRECOND=1 samples with pSGLD (sgld_multichain.py --precond; preconditioner adapted during
# the burn-in, then fixed). Its step is on another scale: set SGLD_LR (and SGLD_LR_FINAL,
# default SGLD_LR/10, the same decay as the plain protocol). Tag _psgld_lr<SGLD_LR>. Without
# PRECOND, SGLD_LR and SGLD_LR_FINAL keep the protocol's 1e-08 and 1e-09.
#
# MAP_EPOCHS=N first moves every chain to the posterior mode with N epochs of Adam on the
# same negative log-posterior (sgld_multichain.py --map_start_epochs; tag _map<N>).
#
# HOLD_LR=1 decays the step from SGLD_LR to SGLD_LR_FINAL over the burn-in only and then keeps
# it at SGLD_LR_FINAL (sgld_multichain.py --hold_lr_after_burn_in; tag _hold<SGLD_LR_FINAL>).
# EPOCHS=N lengthens the chains beyond the protocol's 2500 (tag _ep<N>); the burn-in stays 500.
#
# SAVE_PREDS=N also predicts the whole validation and test sets every N epochs after the burn-in
# (sgld_multichain.py --save_predictions; tag _preds), so the predictive band can be scored.
#
# CPU=1 runs every process on the CPU with THREADS threads (default 1) and reserves no VRAM. For the
# MLP on cached patch means an epoch takes about as long as on a shared GPU (2026-12-20: 1.3 s, 1.1 GB).
#
# Every chain writes its full state (parameters, sampler, step counter, trace) every 25 epochs.
# RESUME_RUN_DIR=<run dir> continues an interrupted run with the same settings: chains whose npz is
# complete are kept, the others continue from their last state (sgld_multichain.py --resume).
#
# Safety: every process reserves its VRAM in the ledger the grid runners share (queue_lib.sh;
# VRAM_DEFAULT sets the reservation when logs/_vram_need.tsv has no sgld row for the cell), then a
# short smoke test (2 chains, 8 epochs) runs, and the real run starts only if the smoke test wrote
# its diagnostics. Both go to separate output roots.
set -u
ARCH=$1; SITE=$2; H=$3; SEED=$4; ROUND=${5:-}
cd "$(dirname "$0")/../.." || exit 1
source scripts/uq/queue_lib.sh

N_CHAINS=4; EPOCHS=${EPOCHS:-2500}; BURN_IN=500
if [ "${PRECOND:-0}" = 1 ]; then
  [ -n "${SGLD_LR:-}" ] || { echo "!!! PRECOND=1 necesita SGLD_LR"; exit 1; }
  SGLD_LR_FINAL=${SGLD_LR_FINAL:-$(python3 -c "print(${SGLD_LR}/10)")}
else
  SGLD_LR=1e-08; SGLD_LR_FINAL=1e-09
fi
SGLD="--sgld_lr $SGLD_LR --sgld_lr_final $SGLD_LR_FINAL --sgld_prior_precision 10.0 --ckpt_every 25 --num_workers 2"

TICKET_ARG=""; TAG="dense"
if [ -n "$ROUND" ]; then
  LDIR=runs/${ARCH}_lottery; [ "${INPUT_STD:-0}" = 1 ] && LDIR=${LDIR}_inputstd
  T=$(ls -d ${LDIR}/${SITE}_H$((H*6))_*_seed${SEED}_* 2>/dev/null | sort | tail -1)
  [ -f "$T/ticket_round${ROUND}.pt" ] || { echo "!!! no existe $T/ticket_round${ROUND}.pt"; exit 1; }
  TICKET_ARG="--ticket $T/ticket_round${ROUND}.pt"; TAG="ticket_r${ROUND}"
  [ "${INPUT_STD:-0}" = 1 ] && TAG="${TAG}_inputstd"
elif [ "${INPUT_STD:-0}" = 1 ]; then
  echo "!!! INPUT_STD=1 necesita una ronda de ticket (0 = la red densa)"; exit 1
fi
LORA_ARG=""
if [ -n "${LORA_RANK:-}" ] && [ "${LORA_RANK}" != 0 ]; then
  LORA_ARG="--lora_rank $LORA_RANK"
  [ "$TAG" = dense ] && TAG="lora_r${LORA_RANK}" || TAG="${TAG}_lora_r${LORA_RANK}"
fi
ORDER_ARG=""
if [ "${CHAIN_DATA_ORDER:-0}" = 1 ]; then ORDER_ARG="--chain_data_order"; TAG="${TAG}_indep"; fi
if [ "${PRECOND:-0}" = 1 ]; then SGLD="$SGLD --precond"; TAG="${TAG}_psgld_lr${SGLD_LR}"; fi
if [ "${MAP_EPOCHS:-0}" != 0 ]; then SGLD="$SGLD --map_start_epochs $MAP_EPOCHS"; TAG="${TAG}_map${MAP_EPOCHS}"; fi
if [ "${HOLD_LR:-0}" = 1 ]; then SGLD="$SGLD --hold_lr_after_burn_in"; TAG="${TAG}_hold${SGLD_LR_FINAL}"; fi
[ "$EPOCHS" != 2500 ] && TAG="${TAG}_ep${EPOCHS}"
if [ "${SAVE_PREDS:-0}" != 0 ]; then SGLD="$SGLD --save_predictions $SAVE_PREDS"; TAG="${TAG}_preds"; fi
if [ "${CPU:-0}" = 1 ]; then
  export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${THREADS:-1} MKL_NUM_THREADS=${THREADS:-1}
fi
reserve() { [ "${CPU:-0}" = 1 ] || gpu_reserve sgld $ARCH $SITE $H $SEED; }
SMOKE_MAP=""; [ "${MAP_EPOCHS:-0}" != 0 ] && SMOKE_MAP="--map_start_epochs 2"   # the smoke test only checks the path
ROOT=runs/sgld_protocol/${ARCH}_${TAG}
LOG=logs/sgld_protocol_${ARCH}_${TAG}_${SITE}_h${H}_s${SEED}

ram_wait ${RAM_MIN:-12000} 200 ${RAM_TIMEOUT:-86400} || exit 1

[ -n "${RESUME_RUN_DIR:-}" ] && SKIP_SMOKE=1
if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  reserve
  echo "=== smoke $ARCH $TAG $SITE h$H s$SEED $(date +%F_%T) ==="
  .venv/bin/python -u scripts/uq/sgld_multichain.py --arch $ARCH --site $SITE --hours_ahead $H --seed $SEED \
    --n_chains 2 --epochs 8 --burn_in 2 --val_every 1 --n_monitor 16 $SGLD $SMOKE_MAP $TICKET_ARG $LORA_ARG $ORDER_ARG \
    --runs_root /tmp/sgld_smoke_${ARCH}_${TAG}_$$ > ${LOG}_smoke.log 2>&1
  if ! ls /tmp/sgld_smoke_${ARCH}_${TAG}_$$/*/summary.json > /dev/null 2>&1; then
    echo "!!! la prueba corta fallo, no lanzo la corrida real: ver ${LOG}_smoke.log"; exit 1
  fi
  rm -rf /tmp/sgld_smoke_${ARCH}_${TAG}_$$
  gpu_release
  echo "=== prueba OK $(date +%F_%T) ==="
fi

RUN_DIR=${RESUME_RUN_DIR:-$ROOT/${SITE}_H$((H*6))_seed${SEED}_$(date -u +%Y%m%d_%H%M%S)}
mkdir -p "$RUN_DIR"
COMMON="--arch $ARCH --site $SITE --hours_ahead $H --seed $SEED --n_chains $N_CHAINS --epochs $EPOCHS --burn_in $BURN_IN $SGLD $TICKET_ARG $LORA_ARG $ORDER_ARG --run_dir $RUN_DIR"
echo "=== corrida real en $RUN_DIR $(date +%F_%T) ${RESUME_RUN_DIR:+(retomada)} ==="
for c in $(seq 0 $((N_CHAINS-1))); do
  if .venv/bin/python -c "import numpy as np,sys; sys.exit(0 if bool(np.load(sys.argv[1])['complete']) else 1)" \
       "$RUN_DIR/chain_$c.npz" 2>/dev/null; then
    echo "--> cadena $c ya completa"; continue
  fi
  ram_wait ${RAM_MIN:-12000} 200 ${RAM_TIMEOUT:-86400} || exit 1
  reserve
  echo "--> cadena $c $(date +%F_%T)"
  .venv/bin/python -u scripts/uq/sgld_multichain.py $COMMON --resume --chain_only $c >> ${LOG}_chain$c.log 2>&1 &
  if [ -f $LEDGER/$$ ]; then   # the chain holds the reservation
    read -r _ mb < $LEDGER/$$; echo "$! $mb" > $LEDGER/sgld_$!; gpu_release
  fi
  [ "${CPU:-0}" = 1 ] || sleep 1200   # deja que la cadena construya datos y reserve VRAM antes de medir la siguiente
done
wait
n=$(ls $RUN_DIR/chain_*.npz 2>/dev/null | wc -l)
echo "=== cadenas terminadas: $n de $N_CHAINS $(date +%F_%T) ==="
.venv/bin/python -u scripts/uq/sgld_multichain.py $COMMON --combine > ${LOG}.log 2>&1
grep -E "split-R-hat|bulk-ESS|VERDICT" ${LOG}.log
echo "=== FIN $(date +%F_%T) ==="
