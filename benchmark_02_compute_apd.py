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
from scipy.spatial.distance import cosine
from tqdm import tqdm

import benchmark_config as cfg


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def build_mixed_t1(embs_baseline, embs_variation, alpha, total_size, rng):
    """Sample a mixed T1 dict: alpha fraction variation, rest baseline."""
    n_var  = round(alpha * total_size)
    n_base = total_size - n_var
    result = {}
    idx = 0
    if n_var > 0 and embs_variation:
        for k in rng.choices(list(embs_variation.keys()), k=n_var):
            result[idx] = embs_variation[k]; idx += 1
    if n_base > 0 and embs_baseline:
        for k in rng.choices(list(embs_baseline.keys()), k=n_base):
            result[idx] = embs_baseline[k]; idx += 1
    return result


def compute_apd(embs_t0, embs_t1, sample_m, resamples_r, rng):
    """APD with subsampling. Returns (mean, se) or (None, None)."""
    ids0, ids1 = list(embs_t0.keys()), list(embs_t1.keys())
    if len(ids0) < 2 or len(ids1) < 2:
        return None, None

    m0, m1 = min(sample_m, len(ids0)), min(sample_m, len(ids1))
    samples = []
    for _ in range(resamples_r):
        s0 = rng.choices(ids0, k=m0)
        s1 = rng.choices(ids1, k=m1)
        dists = [cosine(embs_t0[a], embs_t1[b])
                 for a in s0 for b in s1
                 if not np.isnan(cosine(embs_t0[a], embs_t1[b]))]
        if dists:
            samples.append(np.mean(dists))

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

        for axis, variations in cfg.AXIS_VARIATIONS.items():
            for var in variations:
                var_path = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR,
                                        f"{word}_{axis}_{var}.pkl")
                if not os.path.exists(var_path):
                    print(f"[warn] missing {word}_{axis}_{var}.pkl")
                    continue
                embs_var = load_pkl(var_path)

                for alpha in cfg.ALPHA_LEVELS:
                    embs_t1 = build_mixed_t1(
                        embs_baseline, embs_var, alpha,
                        cfg.BENCHMARK_T1_SIZE, rng,
                    )
                    mean_apd, se_apd = compute_apd(
                        embs_baseline, embs_t1,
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
