#!/bin/bash
# Runs every Table 3 configuration. Non-AS graphs share one pool; AS (dense 23K^2 matrices) runs in a small separate pool.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OTHERS=("Facebook" "Protein-Protein" "ca-HepTh" "LastFM" "Wikipedia")
(
for s in paper code; do $PY repro/run_link_prediction.py --setting $s --workers 6 --graphs "${OTHERS[@]}" --tag _others; done
$PY repro/run_link_prediction.py --setting paper --fix-augment --workers 6 --graphs "${OTHERS[@]}" --tag _others
) > logs/table3_others.log 2>&1 &
(
for s in paper code; do $PY repro/run_link_prediction.py --setting $s --workers 2 --graphs "Autonomous Systems" --tag _AS; done
$PY repro/run_link_prediction.py --setting paper --fix-augment --workers 2 --graphs "Autonomous Systems" --tag _AS
) > logs/table3_AS.log 2>&1 &
wait
