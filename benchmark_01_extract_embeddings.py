#!/usr/bin/env python
"""Extract contextual BERT embeddings from all three Synthetic-LSC axes.

Outputs (saved to outputs/benchmark/embeddings/):

  Target word embeddings — one pkl per (word, axis, variation):
    {word}_baseline.pkl                  T0 for all axes (sentiment baseline)
    {word}_sentiment_positive.pkl
    {word}_sentiment_negative.pkl
    {word}_intensity_high_intensity.pkl
    {word}_intensity_low_intensity.pkl
    {word}_breadth_breadth.pkl

  Feature word embeddings — one pkl per (axis, feature_word):
    feature_sentiment_{fw}.pkl
    feature_intensity_{fw}.pkl
    feature_breadth_{fw}.pkl
"""

import os
import csv
import pickle
import random

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

import benchmark_config as cfg
from benchmark_lexicons import AXIS_FEATURE_WORDS


# ---------------------------------------------------------------------------
# BERT helpers
# ---------------------------------------------------------------------------

def find_target_positions(tokenizer, text, target_word):
    """Token indices for target_word (handles multi-word via underscore)."""
    surface = target_word.replace("_", " ").lower()
    words = surface.split()
    text_words = text.lower().split()

    start_idx = None
    for i in range(len(text_words) - len(words) + 1):
        if text_words[i:i + len(words)] == words:
            start_idx = i
            break
    if start_idx is None:
        return None

    prefix = " ".join(text_words[:start_idx])
    prefix_tokens = tokenizer.tokenize(prefix) if prefix else []
    start_tok = len(prefix_tokens) + 1          # +1 for [CLS]
    end_tok = start_tok + len(tokenizer.tokenize(surface))

    if end_tok > cfg.EMB_MAX_SEQ_LEN - 1:
        return None
    return list(range(start_tok, end_tok))


def extract_embeddings_batch(model, tokenizer, texts, word_positions, device):
    """Avg last-4-layer BERT embeddings at target positions."""
    encodings = tokenizer(
        texts, padding=True, truncation=True,
        max_length=cfg.EMB_MAX_SEQ_LEN, return_tensors="pt",
    )
    encodings = {k: v.to(device) for k, v in encodings.items()}
    with torch.no_grad():
        outputs = model(**encodings, output_hidden_states=True)
    hidden = torch.stack(outputs.hidden_states[-4:]).mean(dim=0)

    embs = []
    for i, pos in enumerate(word_positions):
        if pos and max(pos) < hidden.shape[1]:
            embs.append(hidden[i, pos, :].mean(dim=0).cpu().numpy())
        else:
            embs.append(hidden[i, 0, :].cpu().numpy())   # [CLS] fallback
    return embs


def embed_sentences(model, tokenizer, sentences, target_word, device):
    """Return {idx: embedding} for each sentence where target_word is found."""
    results = {}
    batch_texts, batch_pos, batch_ids = [], [], []

    for idx, text in enumerate(sentences):
        pos = find_target_positions(tokenizer, text, target_word)
        if pos is None:
            continue
        batch_texts.append(text)
        batch_pos.append(pos)
        batch_ids.append(idx)

        if len(batch_texts) >= cfg.EMB_BATCH_SIZE:
            for bid, emb in zip(batch_ids,
                                extract_embeddings_batch(model, tokenizer, batch_texts, batch_pos, device)):
                results[bid] = emb
            batch_texts, batch_pos, batch_ids = [], [], []

    if batch_texts:
        for bid, emb in zip(batch_ids,
                            extract_embeddings_batch(model, tokenizer, batch_texts, batch_pos, device)):
            results[bid] = emb
    return results


def save_pkl(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


# ---------------------------------------------------------------------------
# CSV loaders
# ---------------------------------------------------------------------------

def load_sentiment_csv(word):
    """Returns (baselines, positives, negatives) as lists of strings."""
    path = os.path.join(cfg.SENTIMENT_ALL_YEAR_DIR, f"{word}_synthetic_sentences.csv")
    baselines, positives, negatives = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b, p, n = row.get("baseline","").strip(), \
                      row.get("positive_variation","").strip(), \
                      row.get("negative_variation","").strip()
            if b and p and n:
                baselines.append(b); positives.append(p); negatives.append(n)
    return baselines, positives, negatives


def load_intensity_csv(word):
    """Returns (highs, lows) as lists of strings (baseline shared with sentiment)."""
    path = os.path.join(cfg.INTENSITY_ALL_YEAR_DIR, f"{word}_synthetic_sentences.csv")
    highs, lows = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            h, l = row.get("high_intensity","").strip(), row.get("low_intensity","").strip()
            if h and l:
                highs.append(h); lows.append(l)
    return highs, lows


def load_breadth_csv(word):
    """Returns list of breadth synthetic sentences (all sibling replacements)."""
    path = os.path.join(cfg.BREADTH_ALL_YEAR_DIR, f"{word}_synthetic_sentences.csv")
    sentences = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = row.get("sentence","").strip()
            if s:
                sentences.append(s)
    return sentences


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def expected_target_pkls():
    """All pkl paths that step 01 should produce for target words."""
    paths = []
    for word in cfg.TARGET_WORDS:
        d = cfg.BENCHMARK_EMBEDDINGS_DIR
        paths += [
            os.path.join(d, f"{word}_baseline.pkl"),
            os.path.join(d, f"{word}_sentiment_positive.pkl"),
            os.path.join(d, f"{word}_sentiment_negative.pkl"),
            os.path.join(d, f"{word}_intensity_high_intensity.pkl"),
            os.path.join(d, f"{word}_intensity_low_intensity.pkl"),
            os.path.join(d, f"{word}_breadth_breadth.pkl"),
        ]
    return paths


def expected_feature_pkls():
    """All pkl paths that step 01 should produce for feature words."""
    paths = []
    for axis, feature_words in AXIS_FEATURE_WORDS.items():
        for fw in feature_words:
            paths.append(os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR,
                                      f"feature_{axis}_{fw}.pkl"))
    return paths


def main():
    random.seed(cfg.SEED)
    os.makedirs(cfg.BENCHMARK_EMBEDDINGS_DIR, exist_ok=True)

    print(f"[info] embeddings directory: {cfg.BENCHMARK_EMBEDDINGS_DIR}")

    # Determine what still needs to be done before loading BERT
    missing_target  = [p for p in expected_target_pkls()  if not os.path.exists(p)]
    missing_feature = [p for p in expected_feature_pkls() if not os.path.exists(p)]

    if not missing_target and not missing_feature:
        print("[pass] all embeddings already exist — nothing to do")
        return

    print(f"[info] missing target embeddings:  {len(missing_target)}")
    print(f"[info] missing feature embeddings: {len(missing_feature)}")

    # Load BERT only now that we know work is needed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_NAME)
    model = AutoModel.from_pretrained(cfg.MODEL_NAME, output_hidden_states=True)
    model.eval().to(device)
    print(f"[info] model: {cfg.MODEL_NAME}")

    # We always need baseline sentences for feature word extraction if any
    # feature embeddings are missing — but only load CSVs for those words
    # whose target pkls or feature pkls are actually missing.
    all_sentences = []

    for word in tqdm(cfg.TARGET_WORDS, desc="target embeddings"):
        print(f"\n[word] {word}")

        # --- sentiment (also provides the shared baseline) ---
        baselines, positives, negatives = load_sentiment_csv(word)
        # Collect baselines for feature word extraction if needed
        if missing_feature:
            all_sentences.extend(baselines)

        for tag, sents in [("baseline", baselines),
                            ("sentiment_positive", positives),
                            ("sentiment_negative", negatives)]:
            out = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR, f"{word}_{tag}.pkl")
            if os.path.exists(out):
                print(f"  [skip] {tag}")
                continue
            pool = random.sample(sents, min(cfg.MAX_CONTEXTS_PER_WORD, len(sents)))
            embs = embed_sentences(model, tokenizer, pool, word, device)
            save_pkl(embs, out)
            print(f"  {tag}: {len(embs)} embeddings")

        # --- intensity ---
        highs, lows = load_intensity_csv(word)
        for tag, sents in [("intensity_high_intensity", highs),
                            ("intensity_low_intensity", lows)]:
            out = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR, f"{word}_{tag}.pkl")
            if os.path.exists(out):
                print(f"  [skip] {tag}")
                continue
            pool = random.sample(sents, min(cfg.MAX_CONTEXTS_PER_WORD, len(sents)))
            embs = embed_sentences(model, tokenizer, pool, word, device)
            save_pkl(embs, out)
            print(f"  {tag}: {len(embs)} embeddings")

        # --- breadth ---
        out = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR, f"{word}_breadth_breadth.pkl")
        if not os.path.exists(out):
            breadth_sents = load_breadth_csv(word)
            pool = random.sample(breadth_sents, min(cfg.MAX_CONTEXTS_PER_WORD, len(breadth_sents)))
            embs = embed_sentences(model, tokenizer, pool, word, device)
            save_pkl(embs, out)
            print(f"  breadth_breadth: {len(embs)} embeddings")
        else:
            print("  [skip] breadth_breadth")

    # --- feature word embeddings (one set per axis) ---
    if not missing_feature:
        print("\n[info] all feature embeddings already exist — skipping")
    else:
        print("\n[info] extracting feature word embeddings...")

        for axis, feature_words in AXIS_FEATURE_WORDS.items():
            print(f"  axis: {axis}")
            fw_set = set(feature_words)

            fw_sentences = {fw: [] for fw in feature_words}
            for sent in all_sentences:
                tokens = set(sent.lower().split())
                for fw in tokens & fw_set:
                    fw_sentences[fw].append(sent)

            found = sum(1 for fw in feature_words if fw_sentences[fw])
            print(f"    {found}/{len(feature_words)} feature words found in baselines")

            for fw in tqdm(feature_words, desc=f"  {axis} features", leave=False):
                out = os.path.join(cfg.BENCHMARK_EMBEDDINGS_DIR, f"feature_{axis}_{fw}.pkl")
                if os.path.exists(out):
                    continue
                sents = fw_sentences[fw]
                if not sents:
                    continue
                pool = random.sample(sents, min(cfg.MAX_CONTEXTS_PER_WORD, len(sents)))
                embs = embed_sentences(model, tokenizer, pool, fw, device)
                if embs:
                    save_pkl(embs, out)

    print("\n[pass] all embeddings extracted")


if __name__ == "__main__":
    main()
