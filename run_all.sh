#!/bin/sh
# Rebuilds every result, chart and the demo from scratch. About an hour on a 4-core CPU.
set -e
cd "$(dirname "$0")"
python baseline.py
for seed in 1 2 3 4 5; do python train.py simple_rnn --seed $seed --threads 1; done
for model in gru lstm bigru; do
  for seed in 1 2 3; do python train.py $model --seed $seed --threads 1; done
done
python evaluate.py
python stress_tests.py
python charts.py
python export_web.py
python check_web.py
