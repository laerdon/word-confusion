#!/bin/bash
# Run the full Synthetic-LSC benchmark pipeline.
# Requires: conda activate sshift, GPU recommended for step 01.

set -e

echo "=== Synthetic-LSC Benchmark Pipeline ==="
echo

echo "[step 1/4] Extracting BERT embeddings from CSV data..."
python benchmark_01_extract_embeddings.py

echo
echo "[step 2/4] Computing APD scores..."
python benchmark_02_compute_apd.py

echo
echo "[step 3/4] Training WC classifier and computing WC scores..."
python benchmark_03_word_confusion.py

echo
echo "[step 4/4] Evaluating and generating report..."
python benchmark_04_evaluate.py

echo
echo "=== Done. Outputs in outputs/benchmark/ ==="
