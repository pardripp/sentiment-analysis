#!/bin/sh
# Rebuilds every result, chart and the demo from scratch. About an hour on a 4-core CPU.
set -e
cd "$(dirname "$0")"
python src/baseline.py
for seed in 1 2 3 4 5; do python src/train.py simple_rnn --seed $seed --threads 1; done
for model in gru lstm bigru; do
  for seed in 1 2 3; do python src/train.py $model --seed $seed --threads 1; done
done
python src/evaluate.py
python src/stress_tests.py
python src/charts.py
python src/export_web.py
python src/check_web.py
