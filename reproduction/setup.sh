#!/bin/bash
# One-time setup: Python env, upstream code at pinned commits plus our patches, and raw data.
# Run from the repository root. Requires git, curl, unzip, and uv (https://docs.astral.sh/uv/).
set -euo pipefail
cd "$(dirname "$0")"

# ---- Python 3.9 environment (library versions pinned to early 2023, near the paper's date)
[ -d .venv ] || uv venv --python 3.9 .venv
uv pip install --python .venv -r requirements.txt

# ---- Authors' code (STABLE), node2vec, and GEM (for HOPE), each at a fixed commit
clone() {  # clone <url> <dir> <commit>
  [ -d "$2" ] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3"
}
clone https://github.com/dliu18/stable.git            stable   c89980293ef5f402b05721568fe76da60551293f
clone https://github.com/aditya-grover/node2vec.git   node2vec 883241e825e1473ef9916ac79f6686f5ef6b1603
clone https://github.com/palash1992/GEM.git           GEM      6fc9d1d79e448968770ad45f118fbad8fb7aba45

# Our edits to the authors' code and node2vec (every change is marked "# REPRO:")
for repo in stable node2vec; do
  if git -C "$repo" apply --check "../patches/$repo.patch" 2>/dev/null; then
    git -C "$repo" apply "../patches/$repo.patch"
  else
    echo "patches/$repo.patch already applied (or does not apply); skipping"
  fi
done
uv pip install --python .venv --no-deps -e ./GEM

# ---- Raw data
mkdir -p data_raw/extracted
get() {  # get <url> <file>
  [ -f "data_raw/$2" ] || curl -fsSL "$1" -o "data_raw/$2"
}
get https://snap.stanford.edu/data/facebook_combined.txt.gz       facebook_combined.txt.gz
get https://snap.stanford.edu/data/ca-HepTh.txt.gz                ca-HepTh.txt.gz
get https://snap.stanford.edu/data/email-Enron.txt.gz             email-Enron.txt.gz
get https://snap.stanford.edu/data/lastfm_asia.zip                lastfm_asia.zip
get http://www-personal.umich.edu/~mejn/netdata/as-22july06.zip   as-22july06.zip
get https://snap.stanford.edu/node2vec/Homo_sapiens.mat           Homo_sapiens.mat
get https://snap.stanford.edu/node2vec/POS.mat                    POS.mat

gunzip -c data_raw/facebook_combined.txt.gz > data_raw/extracted/facebook_combined.txt
gunzip -c data_raw/ca-HepTh.txt.gz          > data_raw/extracted/CA-HepTh.txt
gunzip -c data_raw/email-Enron.txt.gz       > data_raw/extracted/Email-Enron.txt
unzip -oq data_raw/lastfm_asia.zip -d data_raw/extracted   # creates data_raw/extracted/lasftm_asia/ (sic)
unzip -oq data_raw/as-22july06.zip -d data_raw/extracted

echo "Setup done. Next: ./run_all.sh (or run the steps in README.md one by one)."
