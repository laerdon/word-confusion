#!/bin/bash
#SBATCH -p lee-interactive
#SBATCH --gres=gpu:1
#SBATCH --mem=60gb
#SBATCH -n 2
#SBATCH --time=24:00:00
#SBATCH --output=/share/lee/semantic_shift_project/laerdon/confusion/outputs/pipeline_%j.log
#SBATCH --error=/share/lee/semantic_shift_project/laerdon/confusion/outputs/pipeline_%j.err

set -e

eval "$(conda shell.bash hook)"
conda activate sshift

cd /share/lee/semantic_shift_project/laerdon/confusion

echo "[info] step 2/6: already done, skipping."

echo "[info] step 3/6: extracting embeddings (gpu)..."
python 03_extract_embeddings.py

echo "[info] step 4/6: computing apd scores..."
python 04_compute_apd.py

echo "[info] step 5/6: training word confusion classifier + scoring..."
python 05_word_confusion.py

echo "[info] step 6/6: evaluating and generating report..."
python 06_evaluate.py

echo "[pass] all steps complete. results in outputs/"
