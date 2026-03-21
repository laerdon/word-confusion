#!/usr/bin/env python
"""Compute APD scores across alpha levels for all three Synthetic-LSC axes.

For each (axis, word, variation, alpha):
  T0 = all baseline embeddings  ({word}_baseline.pkl)
  T1 = mixed pool of:
       round(alpha * T1_SIZE) samples from variation embeddings
     + round((1-alpha) * T1_SIZE) samples from baseline embeddings

Alpha is the graded gold label (analogous to injection probability in the
original pipeline), enabling Spearman rho evaluation.

Output: outputs/benchmark/scores_apd.json
  [{"axis", "word", "variation", "alpha", "apd_mean", "apd_se"}, ...]
"""

import os
import json
import pickle
import random

import numpy as np
from tqdm import tqdm

import benchmark_config as cfg


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def build_mixed_t1(arr_baseline, arr_variation, alpha, total_size, rng):
    """Build a mixed T1 numpy array: alpha fraction variation, rest baseline."""
    n_var  = round(alpha * total_size)
    n_base = total_size - n_var
    parts = []
    if n_var > 0 and len(arr_variation) > 0:
        parts.append(arr_variation[rng.choices(range(len(arr_variation)), k=n_var)])
    if n_base > 0 and len(arr_baseline) > 0:
        parts.append(arr_baseline[rng.choices(range(len(arr_baseline)), k=n_base)])
    return np.vstack(parts) if parts else None


def compute_apd(arr_t0, arr_t1, sample_m, resamples_r, rng):
    """Vectorized APD: one matrix multiply per resample instead of nested loop."""
    if len(arr_t0) < 2 or len(arr_t1) < 2:
        return None, None

    # Pre-normalise once
    norm_t0 = arr_t0 / np.linalg.norm(arr_t0, axis=1, keepdims=True)
    norm_t1 = arr_t1 / np.linalg.norm(arr_t1, axis=1, keepdims=True)

    m0 = min(sample_m, len(arr_t0))
    m1 = min(sample_m, len(arr_t1))

    samples = []
    for _ in range(resamples_r):
        idx0 = rng.choices(range(len(arr_t0)), k=m0)
        idx1 = rng.choices(range(len(arr_t1)), k=m1)
        # cosine distance matrix (m0 × m1) via single BLAS matmul
        dist = 1.0 - norm_t0[idx0] @ norm_t1[idx1].T
        valid = dist[~np.isnan(dist)]
        if len(valid):
            samples.append(valid.mean())

    if not samples:
        return None, None
    return float(np.mean(samples)), float(np.std(samples) / np.sqrt(len(samples)))


def main():
    rng = random.Random(cfg.SEED)
    os.makedirs(cfg.BENCHMARK_OUTPUT_DIR, exist_ok=True)

    records = []

    for word in tqdm(cfg.TARGET_WORDS, desc="words"):
        baseline_path = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR, f"{word}_baseline.pkl")
        if not os.path.exists(baseline_path):
            print(f"[warn] missing baseline for {word}")
            continue
        embs_baseline = load_pkl(baseline_path)

        # Pre-stack baseline once as numpy array
        arr_baseline = np.array(list(embs_baseline.values()))

        for axis, variations in cfg.AXIS_VARIATIONS.items():
            for var in variations:
                var_path = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR,
                                        f"{word}_{axis}_{var}.pkl")
                if not os.path.exists(var_path):
                    print(f"[warn] missing {word}_{axis}_{var}.pkl")
                    continue
                arr_var = np.array(list(load_pkl(var_path).values()))

                for alpha in cfg.ALPHA_LEVELS:
                    arr_t1 = build_mixed_t1(
                        arr_baseline, arr_var, alpha,
                        cfg.BENCHMARK_T1_SIZE, rng,
                    )
                    if arr_t1 is None:
                        continue
                    mean_apd, se_apd = compute_apd(
                        arr_baseline, arr_t1,
                        cfg.APD_SAMPLE_M, cfg.APD_RESAMPLES_R, rng,
                    )
                    if mean_apd is not None:
                        records.append({
                            "axis":      axis,
                            "word":      word,
                            "variation": var,
                            "alpha":     alpha,
                            "apd_mean":  mean_apd,
                            "apd_se":    se_apd,
                        })

    outfile = os.path.join(cfg.BENCHMARK_OUTPUT_DIR, "scores_apd.json")
    with open(outfile, "w") as f:
        json.dump(records, f, indent=2)

    n_axes = len(set(r["axis"] for r in records))
    print(f"[pass] {len(records)} APD records across {n_axes} axes → {outfile}")


if __name__ == "__main__":
    main()
