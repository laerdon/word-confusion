#!/usr/bin/env python
"""extract contextual embeddings for all target/control/feature words."""

import os
import json
import pickle
import random
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModel, AutoConfig, AutoTokenizer
from tqdm import tqdm

import config
from lexicons import FEATURE_WORDS


def extract_embeddings_batch(model, tokenizer, texts, word_positions, device):
    """extract bert embeddings (last 4 layers avg) for target word positions."""
    encodings = tokenizer(
        texts, padding=True, truncation=True,
        max_length=config.EMB_MAX_SEQ_LEN, return_tensors="pt",
    )
    encodings = {k: v.to(device) for k, v in encodings.items()}

    with torch.no_grad():
        outputs = model(**encodings, output_hidden_states=True)

    hidden_states = torch.stack(outputs.hidden_states[-4:], dim=0)
    avg_hidden = hidden_states.mean(dim=0)

    embeddings = []
    for i, wpos_tokens in enumerate(word_positions):
        if wpos_tokens and max(wpos_tokens) < avg_hidden.shape[1]:
            word_emb = avg_hidden[i, wpos_tokens, :].mean(dim=0)
        else:
            word_emb = avg_hidden[i, 0, :]
        embeddings.append(word_emb.cpu().numpy())

    return embeddings


def find_word_token_positions(tokenizer, text, word):
    """find the token indices of a word in the tokenized text."""
    words = text.lower().split()
    try:
        word_idx = words.index(word.lower())
    except ValueError:
        return None

    prefix = " ".join(words[:word_idx])
    if prefix:
        prefix_tokens = tokenizer.tokenize(prefix)
        start_tok = len(prefix_tokens) + 1
    else:
        start_tok = 1

    word_tokens = tokenizer.tokenize(word)
    end_tok = start_tok + len(word_tokens)

    if end_tok > config.EMB_MAX_SEQ_LEN - 1:
        return None

    return list(range(start_tok, end_tok))


def process_word_slice(model, tokenizer, entries, word, device, batch_size):
    """extract embeddings for all entries of one word in one slice."""
    word_embeddings = {}
    batch_texts, batch_positions, batch_ids = [], [], []

    for entry in entries:
        text = entry["text"]
        line_id = entry["line_id"]

        positions = find_word_token_positions(tokenizer, text, word)
        if positions is None:
            continue

        batch_texts.append(text)
        batch_positions.append(positions)
        batch_ids.append(line_id)

        if len(batch_texts) >= batch_size:
            embs = extract_embeddings_batch(model, tokenizer, batch_texts, batch_positions, device)
            for lid, emb in zip(batch_ids, embs):
                word_embeddings[lid] = emb
            batch_texts, batch_positions, batch_ids = [], [], []

    if batch_texts:
        embs = extract_embeddings_batch(model, tokenizer, batch_texts, batch_positions, device)
        for lid, emb in zip(batch_ids, embs):
            word_embeddings[lid] = emb

    return word_embeddings


def main():
    random.seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] using device: {device}")

    os.makedirs(config.EMBEDDINGS_DIR, exist_ok=True)

    model_path = config.FINETUNED_MODEL_DIR
    if not os.path.exists(model_path):
        print(f"[warn] finetuned model not found at {model_path}, using pretrained")
        model_path = config.MODEL_NAME

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model_cfg = AutoConfig.from_pretrained(model_path, output_hidden_states=True)
    model = AutoModel.from_pretrained(model_path, config=model_cfg)
    model.eval()
    model.to(device)
    print(f"[info] model loaded from {model_path}")

    # --- target / control embeddings from synthetic dataset ---

    dataset_path = os.path.join(config.OUTPUT_DIR, "synthetic_dataset.jsonl")
    print(f"[info] loading synthetic dataset from {dataset_path}")

    entries_by_word_slice = defaultdict(list)
    with open(dataset_path) as f:
        for line in f:
            entry = json.loads(line)
            key = (entry["word"], entry["slice"])
            entries_by_word_slice[key].append(entry)

    total_entries = sum(len(v) for v in entries_by_word_slice.values())
    print(f"[info] {total_entries} entries for {len(entries_by_word_slice)} word-slice pairs")

    all_keys = sorted(entries_by_word_slice.keys())
    for word, slice_name in tqdm(all_keys, desc="target/control embeddings"):
        outfile = os.path.join(config.EMBEDDINGS_DIR, f"{word}_{slice_name}.pkl")
        if os.path.exists(outfile):
            continue

        entries = entries_by_word_slice[(word, slice_name)]
        word_embeddings = process_word_slice(
            model, tokenizer, entries, word, device, config.EMB_BATCH_SIZE,
        )

        with open(outfile, "wb") as f:
            pickle.dump(word_embeddings, f)

    print("[info] target/control embeddings done")

    # --- feature word embeddings from original corpus ---

    print("[info] indexing feature word occurrences from original corpus...")
    feature_set = set(FEATURE_WORDS)
    feature_occ = defaultdict(lambda: defaultdict(list))
    max_record = config.MAX_CONTEXTS_PER_WORD * 3

    with open(config.TOKENIZED_FILE) as f:
        for line in tqdm(f, desc="indexing features", mininterval=30):
            data = json.loads(line)
            text = data.get("text", "")
            if not text:
                continue

            source = data["source"]
            line_id = data["id"]
            text_tokens = text.lower().split()
            matches = set(text_tokens) & feature_set

            for fw in matches:
                if len(feature_occ[fw][source]) < max_record:
                    feature_occ[fw][source].append({"line_id": line_id, "text": text})

    print(f"[info] indexed feature words: {len(feature_occ)}")

    max_per_slice = config.MAX_CONTEXTS_PER_WORD

    for fw in tqdm(FEATURE_WORDS, desc="feature embeddings"):
        for source, slice_name in [(config.T0_SOURCE, "t0"), (config.T1_SOURCE, "t1")]:
            outfile = os.path.join(config.EMBEDDINGS_DIR, f"feature_{fw}_{slice_name}.pkl")
            if os.path.exists(outfile):
                continue

            occ_list = feature_occ[fw].get(source, [])
            if len(occ_list) > max_per_slice:
                occ_list = random.sample(occ_list, max_per_slice)

            word_embeddings = process_word_slice(
                model, tokenizer, occ_list, fw, device, config.EMB_BATCH_SIZE,
            )

            with open(outfile, "wb") as f:
                pickle.dump(word_embeddings, f)

    print("[pass] all embeddings extracted")


if __name__ == "__main__":
    main()
