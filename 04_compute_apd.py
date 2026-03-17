#!/usr/bin/env python
"""compute APD change scores from contextual embeddings."""

import os
import json
import pickle
import random

import numpy as np
from scipy.spatial.distance import cosine
from tqdm import tqdm

import config


def compute_apd_with_sampling(embs_t0, embs_t1, sample_m, resamples_r, seed):
    """compute APD with subsampling for stability."""
    rng = random.Random(seed)

    ids_t0 = list(embs_t0.keys())
    ids_t1 = list(embs_t1.keys())

    if len(ids_t0) < 2 or len(ids_t1) < 2:
        return None, None

    m_t0 = min(sample_m, len(ids_t0))
    m_t1 = min(sample_m, len(ids_t1))

    apd_samples = []
    for _ in range(resamples_r):
        sampled_t0 = rng.choices(ids_t0, k=m_t0)
        sampled_t1 = rng.choices(ids_t1, k=m_t1)

        distances = []
        for id0 in sampled_t0:
            for id1 in sampled_t1:
                d = cosine(embs_t0[id0], embs_t1[id1])
                if not np.isnan(d):
                    distances.append(d)

        if distances:
            apd_samples.append(np.mean(distances))

    if not apd_samples:
        return None, None

    return float(np.mean(apd_samples)), float(np.std(apd_samples) / np.sqrt(len(apd_samples)))


def main():
    random.seed(config.SEED)

    with open(os.path.join(config.OUTPUT_DIR, "word_list.json")) as f:
        word_list = json.load(f)

    all_words = []
    for t in word_list["targets"]:
        all_words.append({"word": t["word"], "type": "target", "degree": t["alpha"]})
    for c in word_list["no_change_controls"]:
        all_words.append({"word": c["word"], "type": "no_change", "degree": 0.0})
    for c in word_list["sham_controls"]:
        all_words.append({"word": c["word"], "type": "sham", "degree": 0.0})

    scores = {}
    for entry in tqdm(all_words, desc="computing apd"):
        word = entry["word"]

        t0_path = os.path.join(config.EMBEDDINGS_DIR, f"{word}_t0.pkl")
        t1_path = os.path.join(config.EMBEDDINGS_DIR, f"{word}_t1_prime.pkl")

        if not os.path.exists(t0_path) or not os.path.exists(t1_path):
            print(f"[warn] missing embeddings for {word}")
            continue

        with open(t0_path, "rb") as f:
            embs_t0 = pickle.load(f)
        with open(t1_path, "rb") as f:
            embs_t1 = pickle.load(f)

        mean_apd, se_apd = compute_apd_with_sampling(
            embs_t0, embs_t1,
            config.APD_SAMPLE_M, config.APD_RESAMPLES_R,
            config.SEED,
        )

        if mean_apd is not None:
            scores[word] = {
                "apd_mean": mean_apd,
                "apd_se": se_apd,
                "type": entry["type"],
                "degree": entry["degree"],
                "n_t0": len(embs_t0),
                "n_t1": len(embs_t1),
            }

    outfile = os.path.join(config.OUTPUT_DIR, "scores_apd.json")
    with open(outfile, "w") as f:
        json.dump(scores, f, indent=2)

    print(f"[pass] apd scores saved to {outfile} ({len(scores)} words)")


if __name__ == "__main__":
    main()
