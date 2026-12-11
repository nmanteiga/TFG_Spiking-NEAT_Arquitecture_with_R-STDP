#!/bin/bash

# batch 3 (Dec 2026): the 4 groups trained with the SAME protocol: train_common.py <kind> <seed>
# leave a list empty ("") to skip that group. 10 runs per group later: 806-810, 816-820, 826-830, 836-840
# earlier batches (other scripts): batch 1 snn 101-105, ann 201-205 | pilot rstdp 301-305, lamarck 401-405,
# control 501-505 | batch 2 rstdp 601-610, lamarck 701-705 (train_rstdp.py)
ANN_SEEDS="801 802 803 804 805"         # standard NEAT
SNN_SEEDS="811 812 813 814 815"         # spiking NEAT, button = the output that spiked
CONTROL_SEEDS="821 822 823 824 825"     # spiking NEAT, button = the most charged output, no learning
RSTDP_SEEDS="831 832 833 834 835"       # spiking NEAT + R-STDP

cd "$(dirname "$0")" || exit 1
mkdir -p logs

# safe to launch again after a crash/reboot: finished runs (winner.pkl) are skipped, interrupted ones are resumed
# from their last checkpoint in the same folder, and the log is appended to
run_one() {
    local kind=$1 seed=$2
    local log="logs/${kind}_seed_${seed}.txt"
    local old resume=""
    old=$(ls -d logs/seed_${seed}_* 2>/dev/null | head -1)
    if [ -n "$old" ] && [ -f "$old/winner.pkl" ]; then
        echo "$(date '+%F %T')  skip   $kind seed $seed (already finished)"
        return
    fi
    [ -n "$old" ] && resume="--resume $old"
    echo "$(date '+%F %T')  start  $kind seed $seed $resume"
    if python3 -u train_common.py "$kind" "$seed" $resume >> "$log" 2>&1; then
        echo "$(date '+%F %T')  done   $kind seed $seed"
    else
        echo "$(date '+%F %T')  FAILED $kind seed $seed (see $log)"
    fi
}

echo "$(date '+%F %T')  batch started on $(hostname) with $(python3 --version)"

for seed in $ANN_SEEDS;     do run_one ann "$seed" &           sleep 2; done
for seed in $SNN_SEEDS;     do run_one snn "$seed" &           sleep 2; done
for seed in $CONTROL_SEEDS; do run_one snn_potential "$seed" & sleep 2; done
for seed in $RSTDP_SEEDS;   do run_one rstdp "$seed" &         sleep 2; done

wait
