#!/usr/bin/env python
"""Train one Word Confusion classifier per axis and compute WC scores.

Three classifiers are trained independently:
  sentiment  — positive-valence vs negative-valence feature words
  intensity  — high-magnitude vs low-magnitude feature words
  breadth    — broad/general vs narrow/specific feature words

For each (axis, word, variation, alpha), T1 is built by the same alpha-mixing
strategy as step 02, then JS divergence and positive-mass shift are computed
between the classifier distributions of T0 and T1.

Output: outputs/benchmark/scores_wc.json
  [{"axis", "word", "variation", "alpha", "wc_js", "wc_mass"}, ...]

Classifiers saved to outputs/benchmark/classifier_{axis}.pt
"""

import os
import json
import pickle
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm

import benchmark_config as cfg
from benchmark_lexicons import AXIS_FEATURE_WORDS, AXIS_FEATURE_LABELS


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ConfusionClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def load_feature_embeddings(axis):
    """Load feature word embeddings for one axis. Returns X, y, valid_words."""
    feature_words = AXIS_FEATURE_WORDS[axis]
    X, y, valid_words = [], [], []

    for fw in feature_words:
        path = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR, f"feature_{axis}_{fw}.pkl")
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            embs = pickle.load(f)
        if len(embs) < 5:
            continue
        class_idx = len(valid_words)
        valid_words.append(fw)
        for emb in embs.values():
            X.append(emb); y.append(class_idx)

    return np.array(X), np.array(y), valid_words


def train_classifier(X, y, num_classes, device):
    random.seed(cfg.SEED)
    idx = list(range(len(X)))
    random.shuffle(idx)
    split = int(0.9 * len(idx))
    tr, va = idx[:split], idx[split:]

    Xtr = torch.FloatTensor(X[tr]).to(device)
    ytr = torch.LongTensor(y[tr]).to(device)
    Xva = torch.FloatTensor(X[va]).to(device)
    yva = torch.LongTensor(y[va]).to(device)

    clf = ConfusionClassifier(X.shape[1], num_classes).to(device)
    opt = optim.Adam(clf.parameters(), lr=cfg.WC_LR)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(Xtr, ytr),
                        batch_size=cfg.WC_BATCH_SIZE, shuffle=True)

    best_acc, best_state = 0.0, None
    for epoch in range(cfg.WC_EPOCHS):
        clf.train()
        for xb, yb in loader:
            opt.zero_grad()
            criterion(clf(xb), yb).backward()
            opt.step()

        clf.eval()
        with torch.no_grad():
            acc = (clf(Xva).argmax(1) == yva).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in clf.state_dict().items()}
        print(f"    epoch {epoch+1}/{cfg.WC_EPOCHS}  val_acc={acc:.4f}")

    clf.load_state_dict(best_state)
    print(f"  best val_acc: {best_acc:.4f}")
    return clf


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def get_distribution(clf, embs, device):
    """Average softmax distribution of embeddings through classifier."""
    if not embs:
        return None
    X = torch.FloatTensor(np.array(list(embs.values()))).to(device)
    clf.eval()
    with torch.no_grad():
        return torch.softmax(clf(X), dim=1).mean(0).cpu().numpy()


def build_mixed_t1(embs_baseline, embs_variation, alpha, total_size, rng):
    n_var  = round(alpha * total_size)
    n_base = total_size - n_var
    result = {}; idx = 0
    if n_var > 0 and embs_variation:
        for k in rng.choices(list(embs_variation.keys()), k=n_var):
            result[idx] = embs_variation[k]; idx += 1
    if n_base > 0 and embs_baseline:
        for k in rng.choices(list(embs_baseline.keys()), k=n_base):
            result[idx] = embs_baseline[k]; idx += 1
    return result


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng = random.Random(cfg.SEED)
    os.makedirs(cfg.BENCHMARK_OUTPUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")

    # Train one classifier per axis
    classifiers = {}
    positive_indices = {}

    for axis in cfg.AXIS_VARIATIONS:
        print(f"\n[axis] {axis}")
        X, y, valid_words = load_feature_embeddings(axis)
        num_classes = len(valid_words)
        print(f"  {len(X)} embeddings for {num_classes} feature words")

        if num_classes < 5:
            print(f"  [skip] too few feature words for {axis}")
            continue

        clf = train_classifier(X, y, num_classes, device)
        classifiers[axis] = clf

        # Indices of "positive pole" classes
        labels = AXIS_FEATURE_LABELS[axis]
        positive_indices[axis] = [i for i, w in enumerate(valid_words)
                                   if labels.get(w) == "positive"]

        torch.save({
            "model_state":   clf.state_dict(),
            "feature_words": valid_words,
            "input_dim":     X.shape[1],
        }, os.path.join(cfg.BENCHMARK_OUTPUT_DIR, f"classifier_{axis}.pt"))
        print(f"  classifier saved")

    # Compute WC scores
    records = []

    for word in tqdm(cfg.TARGET_WORDS, desc="words"):
        baseline_path = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR, f"{word}_baseline.pkl")
        if not os.path.exists(baseline_path):
            continue
        embs_baseline = load_pkl(baseline_path)

        for axis, variations in cfg.AXIS_VARIATIONS.items():
            if axis not in classifiers:
                continue
            clf = classifiers[axis]
            pos_idx = positive_indices[axis]

            for var in variations:
                var_path = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR,
                                        f"{word}_{axis}_{var}.pkl")
                if not os.path.exists(var_path):
                    continue
                embs_var = load_pkl(var_path)

                for alpha in cfg.ALPHA_LEVELS:
                    embs_t1 = build_mixed_t1(
                        embs_baseline, embs_var, alpha,
                        cfg.BENCHMARK_T1_SIZE, rng,
                    )
                    dist_t0 = get_distribution(clf, embs_baseline, device)
                    dist_t1 = get_distribution(clf, embs_t1, device)

                    if dist_t0 is None or dist_t1 is None:
                        continue

                    js_div   = float(jensenshannon(dist_t0, dist_t1) ** 2)
                    mass_t0  = float(dist_t0[pos_idx].sum()) if pos_idx else 0.0
                    mass_t1  = float(dist_t1[pos_idx].sum()) if pos_idx else 0.0

                    records.append({
                        "axis":      axis,
                        "word":      word,
                        "variation": var,
                        "alpha":     alpha,
                        "wc_js":     js_div,
                        "wc_mass":   mass_t1 - mass_t0,
                    })

    outfile = os.path.join(cfg.BENCHMARK_OUTPUT_DIR, "scores_wc.json")
    with open(outfile, "w") as f:
        json.dump(records, f, indent=2)

    n_axes = len(set(r["axis"] for r in records))
    print(f"\n[pass] {len(records)} WC records across {n_axes} axes → {outfile}")


if __name__ == "__main__":
    main()
