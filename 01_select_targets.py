#!/usr/bin/env python
"""select target and control word sets from the corpus."""

import os
import json
import random
from collections import defaultdict
from tqdm import tqdm

import config


def main():
    random.seed(config.SEED)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    print("[info] streaming through processed data to compute word frequencies...")

    # word_freq[word][(slice, pos)] = count
    word_freq = defaultdict(lambda: defaultdict(int))
    word_total = defaultdict(int)

    tok_f = open(config.TOKENIZED_FILE)
    pos_f = open(config.POS_TAGGED_FILE)

    line_count = 0
    for tok_line, pos_line in tqdm(zip(tok_f, pos_f), desc="counting", mininterval=30):
        tok_data = json.loads(tok_line)
        pos_data = json.loads(pos_line)

        if tok_data["id"] != pos_data["id"]:
            continue
        if not pos_data.get("aligned", False):
            continue

        tokens = tok_data["tokens"]
        pos_tags = pos_data["pos_tags"]
        source = tok_data["source"]

        if len(tokens) != len(pos_tags):
            continue

        for token_parts, pos in zip(tokens, pos_tags):
            word = "".join(token_parts).lower()
            if len(word) < 2:
                continue
            word_freq[word][(source, pos)] += 1
            word_total[word] += 1

        line_count += 1

    tok_f.close()
    pos_f.close()

    print(f"[info] processed {line_count} aligned sentences")
    print(f"[info] unique words seen: {len(word_freq)}")

    sorted_words = sorted(word_total.keys(), key=lambda w: word_total[w], reverse=True)
    top_freq_words = set(sorted_words[:config.MAX_FREQ_RANK])
    print(f"[info] excluding top {config.MAX_FREQ_RANK} most frequent words")

    candidates = []
    for word in word_freq:
        if word in top_freq_words:
            continue

        freq_t0 = word_freq[word].get((config.T0_SOURCE, config.TARGET_POS), 0)
        freq_t1 = word_freq[word].get((config.T1_SOURCE, config.TARGET_POS), 0)

        if freq_t0 >= config.MIN_COUNT_PER_SLICE and freq_t1 >= config.MIN_COUNT_PER_SLICE:
            candidates.append({
                "word": word,
                "pos": config.TARGET_POS,
                "freq_t0": freq_t0,
                "freq_t1": freq_t1,
                "freq_total": freq_t0 + freq_t1,
            })

    print(f"[info] {len(candidates)} candidate target words after filtering")

    if len(candidates) < config.NUM_TARGETS:
        print(f"[warn] only {len(candidates)} candidates available, using all")
        num_targets = len(candidates)
    else:
        num_targets = config.NUM_TARGETS

    random.shuffle(candidates)
    targets = candidates[:num_targets]

    for i, t in enumerate(targets):
        t["id"] = i
        t["alpha"] = round(random.uniform(0.1, 1.0), 3)

    print(f"[info] selected {len(targets)} target words")

    target_words_set = {t["word"] for t in targets}

    control_pool = []
    for word in word_freq:
        if word in target_words_set or word in top_freq_words:
            continue

        freq_t0 = word_freq[word].get((config.T0_SOURCE, config.TARGET_POS), 0)
        freq_t1 = word_freq[word].get((config.T1_SOURCE, config.TARGET_POS), 0)

        if freq_t0 >= config.MIN_COUNT_PER_SLICE and freq_t1 >= config.MIN_COUNT_PER_SLICE:
            control_pool.append({
                "word": word,
                "pos": config.TARGET_POS,
                "freq_t0": freq_t0,
                "freq_t1": freq_t1,
                "freq_total": freq_t0 + freq_t1,
            })

    random.shuffle(control_pool)

    no_change_controls = []
    sham_controls = []
    used_controls = set()

    for target in targets:
        target_freq = target["freq_total"]
        matched = []
        for c in control_pool:
            if c["word"] in used_controls:
                continue
            if 0.5 * target_freq <= c["freq_total"] <= 2.0 * target_freq:
                matched.append(c)
            if len(matched) >= config.NUM_CONTROLS_PER_TARGET:
                break

        for j, ctrl in enumerate(matched):
            ctrl_entry = {
                "word": ctrl["word"],
                "pos": ctrl["pos"],
                "freq_t0": ctrl["freq_t0"],
                "freq_t1": ctrl["freq_t1"],
                "freq_total": ctrl["freq_total"],
                "matched_target_id": target["id"],
            }
            used_controls.add(ctrl["word"])

            if j == 0:
                ctrl_entry["id"] = len(no_change_controls)
                ctrl_entry["type"] = "no_change"
                no_change_controls.append(ctrl_entry)
            else:
                ctrl_entry["id"] = len(sham_controls)
                ctrl_entry["type"] = "sham"
                sham_controls.append(ctrl_entry)

    print(f"[info] selected {len(no_change_controls)} no-change controls")
    print(f"[info] selected {len(sham_controls)} sham controls")

    word_list = {
        "targets": targets,
        "no_change_controls": no_change_controls,
        "sham_controls": sham_controls,
        "config": {
            "seed": config.SEED,
            "min_count_per_slice": config.MIN_COUNT_PER_SLICE,
            "max_freq_rank": config.MAX_FREQ_RANK,
            "target_pos": config.TARGET_POS,
            "num_targets": num_targets,
            "num_controls_per_target": config.NUM_CONTROLS_PER_TARGET,
            "t0_source": config.T0_SOURCE,
            "t1_source": config.T1_SOURCE,
        },
    }

    outfile = os.path.join(config.OUTPUT_DIR, "word_list.json")
    with open(outfile, "w") as f:
        json.dump(word_list, f, indent=2)

    print(f"[pass] word list saved to {outfile}")

    alphas = [t["alpha"] for t in targets]
    print(f"[info] alpha range: [{min(alphas):.3f}, {max(alphas):.3f}], mean: {sum(alphas)/len(alphas):.3f}")


if __name__ == "__main__":
    main()
