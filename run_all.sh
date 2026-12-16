#!/bin/bash
# Runs the full reproduction in order. Expect most of a day on a laptop; Table 3 alone took
# about 3.5 hours on an Apple-silicon Mac (24 GB RAM). Logs go to logs/, outputs to results/.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
PY=$ROOT/.venv/bin/python
mkdir -p logs results/figures stable/cores stable/embeddings stable/embeddings_all_cores

echo "[1/8] Edgelists + Table 2"
$PY repro/prepare_data.py | tee logs/table2.log

echo "[2/8] k-core decomposition"
(cd stable && $PY find_cores.py) > logs/find_cores.log 2>&1

echo "[3/8] SHARE embeddings (every k-core, PCA/LE/HOPE/node2vec, d = 2, 10, 20)"
# all_cores_AS_hope.json is not run: HOPE on Autonomous Systems needs more than 20 GB of RAM.
for cfg in repro/configs/karate.json repro/configs/all_cores_{facebook,lastfm,physics,ppi,wiki,AS,BA-5,BA-10,ER-2,ER-4}.json; do
  name=$(basename "$cfg" .json)
  (cd stable && PYTHONPATH=stable-alg $PY -W ignore embed_cores.py "../$cfg") > "logs/share_$name.log" 2>&1
done

echo "[4/8] Figures 1, 3-7 (SHARE analysis + regression)"
$PY repro/share_analysis.py > logs/share_analysis.log 2>&1

echo "[5/8] Figure 2 (Facebook toy example, authors' script, unmodified)"
(cd stable/evaluate && $PY link-prediction-toy.py) > logs/fig2_toy.log 2>&1
cp stable/evaluate/link-prediction-toy.csv results/
$PY repro/fig2_plot.py

echo "[6/8] Table 3 (link prediction; code setting, paper setting, paper setting + shared-graph fix)"
./repro/run_table3.sh
$PY repro/table3.py > logs/table3.log 2>&1
$PY repro/table3_image.py

echo "[7/8] Figure 9 (Theorem 3.1; our own code, the repo has none)"
$PY repro/fig9_theorem.py > logs/fig9.log 2>&1

echo "[8/8] Figure 10 (stability-error ratio)"
for g in Facebook LastFM ca-HepTh Protein-Protein "Autonomous Systems" Wikipedia; do
  $PY repro/run_stability_error.py "$g" > "logs/fig10_$g.log" 2>&1
done
$PY repro/fig10.py
$PY repro/export_plot_data.py > /dev/null

echo "Done. See results/."
