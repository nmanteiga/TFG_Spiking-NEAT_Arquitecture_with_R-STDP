#!/bin/bash

# batch 3 (Dec 2026): the 4 groups trained with the SAME protocol: train_common.py <kind> <seed>
# leave a list empty ("") to skip that group. 10 runs per group later: 806-810, 816-820, 826-830, 836-840
#   ./run_batch.sh            -> up to 500 generations (the main comparison)
#   ./run_batch.sh 1000 10    -> extension: the runs that have not solved the level go on up to 1000 generations, with
#                                low priority (nice 10) so that other runs on the same PC go first
# other seeds without editing this file, for example only the R-STDP runs of stage 6:
#   ANN_SEEDS= SNN_SEEDS= CONTROL_SEEDS= RSTDP_SEEDS="836 837 838 839 840" ./run_batch.sh 1000
# earlier batches (other scripts): batch 1 snn 101-105, ann 201-205 | pilot rstdp 301-305, lamarck 401-405,
# control 501-505 | batch 2 rstdp 601-610, lamarck 701-705 (train_rstdp.py)
ANN_SEEDS=${ANN_SEEDS-"801 802 803 804 805"}         # standard NEAT
SNN_SEEDS=${SNN_SEEDS-"811 812 813 814 815"}         # spiking NEAT, button = the output that spiked
CONTROL_SEEDS=${CONTROL_SEEDS-"821 822 823 824 825"}     # spiking NEAT, button = the most charged output, no learning
RSTDP_SEEDS=${RSTDP_SEEDS-"831 832 833 834 835"}       # spiking NEAT + R-STDP
LOWCOST_SEEDS=${LOWCOST_SEEDS-""}      # spiking NEAT + R-STDP with low-cost learning (stage 6: 841 842 843 844 845)

LIMIT=${1:-500}         # maximum number of generations
NICE=${2:-0}            # 0 = normal priority, 19 = the lowest

cd "$(dirname "$0")" || exit 1
mkdir -p logs

# finished = it has a winner, and it solved the level or already trained up to LIMIT generations
finished() {
    [ -f "$1/winner.pkl" ] && python3 -c 'import json, sys
s = json.load(open(sys.argv[1] + "/run_summary.json"))
sys.exit(0 if s["solved"] or s["max_generations"] >= int(sys.argv[2]) else 1)' "$1" "$LIMIT"
}

# safe to launch again after a crash/reboot: finished runs are skipped, interrupted ones are resumed
# from their last checkpoint in the same folder, and the log is appended to
run_one() {
    local kind=$1 seed=$2
    local log="logs/${kind}_seed_${seed}.txt"
    local old resume=""
    # already training (launched before)? wait for it to end, never train the same run twice at the same time
    if pgrep -f "train_common.py $kind $seed( |\$)" > /dev/null; then
        echo "$(date '+%F %T')  wait   $kind seed $seed (still training)"
        while pgrep -f "train_common.py $kind $seed( |\$)" > /dev/null; do sleep 60; done
    fi
    old=$(ls -d logs/seed_${seed}_* 2>/dev/null | head -1)
    if [ -n "$old" ] && finished "$old"; then
        echo "$(date '+%F %T')  skip   $kind seed $seed (already finished)"
        return
    fi
    [ -n "$old" ] && resume="--resume $old"
    echo "$(date '+%F %T')  start  $kind seed $seed $resume"
    if nice -n "$NICE" python3 -u train_common.py "$kind" "$seed" --generations "$LIMIT" $resume >> "$log" 2>&1; then
        echo "$(date '+%F %T')  done   $kind seed $seed"
    else
        echo "$(date '+%F %T')  FAILED $kind seed $seed (see $log)"
    fi
}

echo "$(date '+%F %T')  batch started on $(hostname) with $(python3 --version), up to $LIMIT generations, nice $NICE"

for seed in $ANN_SEEDS;     do run_one ann "$seed" &           sleep 2; done
for seed in $SNN_SEEDS;     do run_one snn "$seed" &           sleep 2; done
for seed in $CONTROL_SEEDS; do run_one snn_potential "$seed" & sleep 2; done
for seed in $RSTDP_SEEDS;   do run_one rstdp "$seed" &         sleep 2; done
for seed in $LOWCOST_SEEDS; do run_one rstdp_lowcost "$seed" & sleep 2; done

wait
