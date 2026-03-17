#!/usr/bin/env python
"""train word confusion classifier and compute change scores."""

import os
import json
import pickle
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial.distance import jensenshannon
from tqdm import tqdm

import config
from lexicons import FEATURE_WORDS, FEATURE_WORD_LABELS


class ConfusionClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))


def load_feature_embeddings():
    """load embeddings for all feature words from both slices."""
    X, y = [], []
    valid_feature_words = []

    for fw in FEATURE_WORDS:
        fw_embs = []
        for slice_name in ["t0", "t1"]:
            path = os.path.join(config.EMBEDDINGS_DIR, f"feature_{fw}_{slice_name}.pkl")
            if os.path.exists(path):
                with open(path, "rb") as f:
                    embs = pickle.load(f)
                fw_embs.extend(embs.values())

        if len(fw_embs) >= 5:
            valid_feature_words.append(fw)
            class_idx = len(valid_feature_words) - 1
            for emb in fw_embs:
                X.append(emb)
                y.append(class_idx)

    return np.array(X), np.array(y), valid_feature_words


def train_classifier(X, y, num_classes, device):
    """train the confusion classifier."""
    random.seed(config.SEED)
    indices = list(range(len(X)))
    random.shuffle(indices)
    split = int(0.9 * len(indices))
    train_idx, val_idx = indices[:split], indices[split:]

    X_train = torch.FloatTensor(X[train_idx]).to(device)
    y_train = torch.LongTensor(y[train_idx]).to(device)
    X_val = torch.FloatTensor(X[val_idx]).to(device)
    y_val = torch.LongTensor(y[val_idx]).to(device)

    input_dim = X.shape[1]
    clf = ConfusionClassifier(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(clf.parameters(), lr=config.WC_LR)

    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=config.WC_BATCH_SIZE, shuffle=True)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(config.WC_EPOCHS):
        clf.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = clf(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        clf.eval()
        with torch.no_grad():
            val_logits = clf(X_val)
            val_preds = val_logits.argmax(dim=1)
            val_acc = (val_preds == y_val).float().mean().item()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.clone() for k, v in clf.state_dict().items()}

        print(f"  epoch {epoch+1}/{config.WC_EPOCHS}: "
              f"loss={total_loss/len(train_loader):.4f}, val_acc={val_acc:.4f}")

    clf.load_state_dict(best_state)
    print(f"[info] best validation accuracy: {best_val_acc:.4f}")
    return clf


def get_confusion_distribution(clf, embeddings, device):
    """get average prediction distribution over feature words."""
    if not embeddings:
        return None

    X = torch.FloatTensor(np.array(list(embeddings.values()))).to(device)

    clf.eval()
    with torch.no_grad():
        logits = clf(X)
        probs = torch.softmax(logits, dim=1)
        avg_probs = probs.mean(dim=0).cpu().numpy()

    return avg_probs


def main():
    random.seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] using device: {device}")

    print("[info] loading feature word embeddings...")
    X, y, valid_feature_words = load_feature_embeddings()
    num_classes = len(valid_feature_words)
    print(f"[info] {len(X)} embeddings for {num_classes} feature words")

    if num_classes < 5:
        print("[error] too few feature words with sufficient embeddings")
        return

    print("[info] training confusion classifier...")
    clf = train_classifier(X, y, num_classes, device)

    clf_path = os.path.join(config.OUTPUT_DIR, "confusion_classifier.pt")
    torch.save({
        "model_state": clf.state_dict(),
        "feature_words": valid_feature_words,
        "input_dim": X.shape[1],
    }, clf_path)
    print(f"[info] classifier saved to {clf_path}")

    pos_indices = [i for i, fw in enumerate(valid_feature_words)
                   if FEATURE_WORD_LABELS.get(fw) == "positive"]
    neg_indices = [i for i, fw in enumerate(valid_feature_words)
                   if FEATURE_WORD_LABELS.get(fw) == "negative"]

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
    for entry in tqdm(all_words, desc="computing wc scores"):
        word = entry["word"]

        t0_path = os.path.join(config.EMBEDDINGS_DIR, f"{word}_t0.pkl")
        t1_path = os.path.join(config.EMBEDDINGS_DIR, f"{word}_t1_prime.pkl")

        if not os.path.exists(t0_path) or not os.path.exists(t1_path):
            continue

        with open(t0_path, "rb") as f:
            embs_t0 = pickle.load(f)
        with open(t1_path, "rb") as f:
            embs_t1 = pickle.load(f)

        dist_t0 = get_confusion_distribution(clf, embs_t0, device)
        dist_t1 = get_confusion_distribution(clf, embs_t1, device)

        if dist_t0 is None or dist_t1 is None:
            continue

        js_div = float(jensenshannon(dist_t0, dist_t1) ** 2)

        pos_mass_t0 = float(dist_t0[pos_indices].sum()) if pos_indices else 0.0
        pos_mass_t1 = float(dist_t1[pos_indices].sum()) if pos_indices else 0.0
        mass_shift = pos_mass_t1 - pos_mass_t0

        scores[word] = {
            "wc_js_div": js_div,
            "wc_mass_shift": mass_shift,
            "type": entry["type"],
            "degree": entry["degree"],
            "n_t0": len(embs_t0),
            "n_t1": len(embs_t1),
        }

    outfile = os.path.join(config.OUTPUT_DIR, "scores_wc.json")
    with open(outfile, "w") as f:
        json.dump(scores, f, indent=2)

    print(f"[pass] word confusion scores saved to {outfile} ({len(scores)} words)")


if __name__ == "__main__":
    main()
