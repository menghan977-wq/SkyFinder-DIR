#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/skyfinder-dir"
common=(--data_dir ../data --csv_path data/skyfinder.csv --store_root ../reruns --device cuda --workers 8 --batch_size 256 --seed 0 --epoch 90 --lr 0.001 --schedule 60 80 --lds_ks 9 --lds_sigma 1 --fds_ks 9 --fds_sigma 1)
python train.py "${common[@]}" --run_name vanilla
python train.py "${common[@]}" --run_name sqinv --reweight sqrt_inv
python train.py "${common[@]}" --run_name sqinv_lds --reweight sqrt_inv --lds
python train.py "${common[@]}" --run_name sqinv_fds --reweight sqrt_inv --fds
python train.py "${common[@]}" --run_name sqinv_lds_fds --reweight sqrt_inv --lds --fds
