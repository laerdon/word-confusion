#!/usr/bin/env python
"""inject graded amelioration into t1 contexts for target words."""

import os
import json
import random
from collections import defaultdict
from tqdm import tqdm

import config
from lexicons import AMELIORATION_SWAPS, POSITIVE_MODIFIERS, SHAM_SWAPS


def apply_amelioration_edit(tokens, word_pos, window_k):
    """apply window adjective swap or insert positive modifier."""
    edited = list(tokens)
    edit_type = None

    start = max(0, word_pos - window_k)
    end = min(len(tokens), word_pos + window_k + 1)

    for i in range(start, end):
        if i == word_pos:
            continue
        if edited[i].lower() in AMELIORATION_SWAPS:
            edited[i] = AMELIORATION_SWAPS[edited[i].lower()]
            edit_type = "adj_swap"
            break

    if edit_type is None:
        modifier = random.choice(POSITIVE_MODIFIERS)
        edited.insert(word_pos, modifier)
        edit_type = "modifier_insert"

    return " ".join(edited), edit_type


def apply_sham_edit(tokens, word_pos, window_k):
    """apply neutral surface change without sentiment shift."""
    edited = list(tokens)
    edit_type = None

    start = max(0, word_pos - window_k)
    end = min(len(tokens), word_pos + window_k + 1)

    for i in range(start, end):
        if i == word_pos:
            continue
        if edited[i].lower() in SHAM_SWAPS:
            edited[i] = SHAM_SWAPS[edited[i].lower()]
            edit_type = "sham_swap"
            break

    return " ".join(edited), edit_type


def main():
    random.seed(config.SEED)

    word_list_path = os.path.join(config.OUTPUT_DIR, "word_list.json")
    with open(word_list_path) as f:
        word_list = json.load(f)

    targets = {t["word"]: t for t in word_list["targets"]}
    no_change_controls = {c["word"]: c for c in word_list["no_change_controls"]}
    sham_controls = {c["word"]: c for c in word_list["sham_controls"]}

    all_words = set(targets.keys()) | set(no_change_controls.keys()) | set(sham_controls.keys())
    print(f"[info] tracking {len(all_words)} words "
          f"({len(targets)} targets, {len(no_change_controls)} no-change, "
          f"{len(sham_controls)} sham)")

    print("[info] indexing word occurrences from tokenized data...")

    # occurrences[word][slice] = [(line_id, text, word_position), ...]
    occurrences = defaultdict(lambda: defaultdict(list))
    max_record = config.MAX_CONTEXTS_PER_WORD * 3

    with open(config.TOKENIZED_FILE) as f:
        for line in tqdm(f, desc="indexing", mininterval=30):
            data = json.loads(line)
            source = data["source"]
            text = data.get("text", "")
            line_id = data["id"]

            if not text:
                continue

            text_tokens = text.lower().split()
            tokens_set = set(text_tokens)
            matches = tokens_set & all_words

            for word in matches:
                if len(occurrences[word][source]) >= max_record:
                    continue
                first_pos = text_tokens.index(word)
                occurrences[word][source].append((line_id, text, first_pos))

    print(f"[info] indexed occurrences for {len(occurrences)} words")

    print("[info] generating synthetic dataset...")

    dataset = []
    edit_stats = defaultdict(int)
    max_n = config.MAX_CONTEXTS_PER_WORD

    for word, info in targets.items():
        alpha = info["alpha"]

        t0_occ = occurrences[word].get(config.T0_SOURCE, [])
        if len(t0_occ) > max_n:
            t0_occ = random.sample(t0_occ, max_n)

        for line_id, text, wpos in t0_occ:
            dataset.append({
                "word": word, "slice": "t0", "line_id": line_id,
                "text": text, "degree": alpha,
                "edit_stats": {"edited": False, "edit_type": None},
            })

        t1_occ = occurrences[word].get(config.T1_SOURCE, [])
        if len(t1_occ) > max_n:
            t1_occ = random.sample(t1_occ, max_n)

        for line_id, text, wpos in t1_occ:
            tokens = text.split()
            if random.random() < alpha:
                edited_text, etype = apply_amelioration_edit(tokens, wpos, config.EDIT_WINDOW_K)
                dataset.append({
                    "word": word, "slice": "t1_prime", "line_id": line_id,
                    "text": edited_text, "original_text": text, "degree": alpha,
                    "edit_stats": {"edited": True, "edit_type": etype},
                })
                edit_stats[etype] += 1
            else:
                dataset.append({
                    "word": word, "slice": "t1_prime", "line_id": line_id,
                    "text": text, "degree": alpha,
                    "edit_stats": {"edited": False, "edit_type": None},
                })
                edit_stats["no_edit"] += 1

    for word, info in no_change_controls.items():
        for src_key, slice_label in [(config.T0_SOURCE, "t0"), (config.T1_SOURCE, "t1_prime")]:
            occ = occurrences[word].get(src_key, [])
            if len(occ) > max_n:
                occ = random.sample(occ, max_n)
            for line_id, text, wpos in occ:
                dataset.append({
                    "word": word, "slice": slice_label, "line_id": line_id,
                    "text": text, "degree": 0.0,
                    "edit_stats": {"edited": False, "edit_type": None},
                })

    for word, info in sham_controls.items():
        t0_occ = occurrences[word].get(config.T0_SOURCE, [])
        if len(t0_occ) > max_n:
            t0_occ = random.sample(t0_occ, max_n)
        for line_id, text, wpos in t0_occ:
            dataset.append({
                "word": word, "slice": "t0", "line_id": line_id,
                "text": text, "degree": 0.0,
                "edit_stats": {"edited": False, "edit_type": None},
            })

        t1_occ = occurrences[word].get(config.T1_SOURCE, [])
        if len(t1_occ) > max_n:
            t1_occ = random.sample(t1_occ, max_n)
        for line_id, text, wpos in t1_occ:
            tokens = text.split()
            edited_text, etype = apply_sham_edit(tokens, wpos, config.EDIT_WINDOW_K)
            if etype:
                dataset.append({
                    "word": word, "slice": "t1_prime", "line_id": line_id,
                    "text": edited_text, "original_text": text, "degree": 0.0,
                    "edit_stats": {"edited": True, "edit_type": etype},
                })
                edit_stats["sham_swap"] += 1
            else:
                dataset.append({
                    "word": word, "slice": "t1_prime", "line_id": line_id,
                    "text": text, "degree": 0.0,
                    "edit_stats": {"edited": False, "edit_type": None},
                })

    outfile = os.path.join(config.OUTPUT_DIR, "synthetic_dataset.jsonl")
    with open(outfile, "w") as f:
        for entry in dataset:
            f.write(json.dumps(entry) + "\n")

    print(f"[pass] synthetic dataset saved to {outfile} ({len(dataset)} entries)")
    print(f"[info] edit stats: {dict(edit_stats)}")


if __name__ == "__main__":
    main()
