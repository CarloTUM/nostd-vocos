#!/bin/sh
# Start one training per GPU, four model sizes side by side.
#
#   sh launch.sh bench            time 150 steps of each and print the rates
#   sh launch.sh STEPS STOP_AT    train; STOP_AT is a unix time to stop at latest
set -eu
mode=$1
stop=${2:-}
mkdir -p runs
gpu=0
for spec in "xs 32 96 2" "s 64 192 4" "l 192 576 6" "full 512 1536 8"; do
    set -- $spec
    if [ "$mode" = bench ]; then
        CUDA_VISIBLE_DEVICES=$gpu python -W ignore train.py --data data16k --out runs/bench-$1 \
            --dim "$2" --inter "$3" --layers "$4" --bench 150 > "runs/bench-$1.out" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES=$gpu nohup python -W ignore train.py --data data16k --out "runs/$1" \
            --dim "$2" --inter "$3" --layers "$4" --max-steps "$mode" --stop-at "$stop" > "runs/$1.out" 2>&1 &
    fi
    gpu=$((gpu + 1))
done
if [ "$mode" = bench ]; then
    wait
    grep -h '"event": "bench"' runs/bench-*.out || tail -n 20 runs/bench-*.out
fi
