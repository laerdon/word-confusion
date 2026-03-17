#!/bin/bash
# synthetic amelioration benchmark -- orchestration script
#
# gpu launch (run this first, then execute this script inside the session):
#   srun -p lee-interactive --gres=gpu:1 --mem=60gb -n 2 --time=24:00:00 --pty /bin/bash
#   conda activate sshift
#   bash run_all.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "[info] step 1/6: selecting target and control words..."
python 01_select_targets.py

echo "[info] step 2/6: injecting amelioration edits..."
python 02_inject_amelioration.py

echo "[info] step 3/6: extracting embeddings (gpu)..."
python 03_extract_embeddings.py

echo "[info] step 4/6: computing apd scores..."
python 04_compute_apd.py

echo "[info] step 5/6: training word confusion classifier + scoring..."
python 05_word_confusion.py

echo "[info] step 6/6: evaluating and generating report..."
python 06_evaluate.py

echo "[pass] all steps complete. results in outputs/"
