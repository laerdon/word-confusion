#!/usr/bin/env python
"""evaluate APD and word confusion scores against gold labels."""

import os
import json
import csv

import numpy as np
from scipy.stats import spearmanr

import config


def discovery_at_k(words_ranked, gold_labels, k):
    """fraction of top-k that are truly changed (degree > 0)."""
    top_k = words_ranked[:k]
    n_changed = sum(1 for w in top_k if gold_labels[w] > 0)
    return n_changed / k if k > 0 else 0.0


def calibration_bins(scores, gold_labels, n_bins=5):
    """bin by predicted score, report mean gold label per bin."""
    if not scores:
        return []

    sorted_items = sorted(scores.items(), key=lambda x: x[1])
    bin_size = max(1, len(sorted_items) // n_bins)

    bins = []
    for i in range(0, len(sorted_items), bin_size):
        chunk = sorted_items[i:i + bin_size]
        mean_score = np.mean([s for _, s in chunk])
        mean_gold = np.mean([gold_labels[w] for w, _ in chunk])
        bins.append({
            "bin_mean_score": float(mean_score),
            "bin_mean_gold": float(mean_gold),
            "n": len(chunk),
        })

    return bins


def auc_separation(scores, gold_labels, thresholds):
    """AUC for classifying changed vs unchanged at various tau."""
    from sklearn.metrics import roc_auc_score

    results = {}
    for tau in thresholds:
        y_true = [1 if gold_labels[w] > tau else 0 for w in scores]
        y_score = [scores[w] for w in scores]

        if sum(y_true) == 0 or sum(y_true) == len(y_true):
            results[str(tau)] = None
            continue

        results[str(tau)] = float(roc_auc_score(y_true, y_score))

    return results


def evaluate_method(method_name, scores_dict, gold_labels, k_values):
    """full evaluation suite for one method."""
    common = sorted(set(scores_dict.keys()) & set(gold_labels.keys()))
    scores = {w: scores_dict[w] for w in common}
    gold = {w: gold_labels[w] for w in common}

    if len(common) < 10:
        return {"error": f"only {len(common)} common words"}

    s_vals = [scores[w] for w in common]
    g_vals = [gold[w] for w in common]
    rho, pval = spearmanr(s_vals, g_vals)

    ranked = sorted(common, key=lambda w: scores[w], reverse=True)
    disc_at_k = {}
    for k in k_values:
        if k <= len(ranked):
            disc_at_k[k] = discovery_at_k(ranked, gold, k)

    cal_bins = calibration_bins(scores, gold)
    auc = auc_separation(scores, gold, [0.0, 0.2, 0.5])

    return {
        "method": method_name,
        "n_words": len(common),
        "spearman_rho": float(rho),
        "spearman_pval": float(pval),
        "discovery_at_k": disc_at_k,
        "calibration": cal_bins,
        "auc_separation": auc,
    }


def main():
    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    with open(os.path.join(config.OUTPUT_DIR, "word_list.json")) as f:
        word_list = json.load(f)

    gold_labels = {}
    word_types = {}
    for t in word_list["targets"]:
        gold_labels[t["word"]] = t["alpha"]
        word_types[t["word"]] = "target"
    for c in word_list["no_change_controls"]:
        gold_labels[c["word"]] = 0.0
        word_types[c["word"]] = "no_change"
    for c in word_list["sham_controls"]:
        gold_labels[c["word"]] = 0.0
        word_types[c["word"]] = "sham"

    apd_scores_raw = {}
    apd_path = os.path.join(config.OUTPUT_DIR, "scores_apd.json")
    if os.path.exists(apd_path):
        with open(apd_path) as f:
            apd_data = json.load(f)
        for w, v in apd_data.items():
            apd_scores_raw[w] = v["apd_mean"]

    wc_scores_js = {}
    wc_scores_mass = {}
    wc_path = os.path.join(config.OUTPUT_DIR, "scores_wc.json")
    if os.path.exists(wc_path):
        with open(wc_path) as f:
            wc_data = json.load(f)
        for w, v in wc_data.items():
            wc_scores_js[w] = v["wc_js_div"]
            wc_scores_mass[w] = v["wc_mass_shift"]

    k_values = [10, 20, 50, 100]

    results = {}
    if apd_scores_raw:
        results["apd"] = evaluate_method("apd", apd_scores_raw, gold_labels, k_values)
    if wc_scores_js:
        results["wc_js"] = evaluate_method("word confusion (js div)", wc_scores_js, gold_labels, k_values)
    if wc_scores_mass:
        results["wc_mass"] = evaluate_method("word confusion (mass shift)", wc_scores_mass, gold_labels, k_values)

    # scores.csv
    csv_path = os.path.join(config.OUTPUT_DIR, "scores.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "degree", "type", "apd_score", "wc_js_score", "wc_mass_score"])
        for w in sorted(gold_labels.keys()):
            writer.writerow([
                w,
                gold_labels.get(w, 0.0),
                word_types.get(w, "unknown"),
                apd_scores_raw.get(w, ""),
                wc_scores_js.get(w, ""),
                wc_scores_mass.get(w, ""),
            ])
    print(f"[pass] scores written to {csv_path}")

    # report.txt
    report_path = os.path.join(config.OUTPUT_DIR, "report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("synthetic amelioration benchmark -- evaluation report\n")
        f.write("=" * 70 + "\n\n")

        n_targets = sum(1 for v in gold_labels.values() if v > 0)
        n_controls = sum(1 for v in gold_labels.values() if v == 0)
        f.write(f"total words evaluated: {len(gold_labels)}\n")
        f.write(f"  targets (degree > 0): {n_targets}\n")
        f.write(f"  controls (degree = 0): {n_controls}\n\n")

        for method_key, res in results.items():
            f.write("-" * 50 + "\n")
            f.write(f"method: {res['method']}\n")
            f.write(f"  n_words: {res['n_words']}\n")
            f.write(f"  spearman rho: {res['spearman_rho']:.4f} "
                    f"(p={res['spearman_pval']:.2e})\n")

            f.write("  discovery@k:\n")
            for k, v in res["discovery_at_k"].items():
                f.write(f"    @{k}: {v:.3f}\n")

            f.write("  calibration bins:\n")
            for b in res["calibration"]:
                f.write(f"    score={b['bin_mean_score']:.4f} -> "
                        f"gold={b['bin_mean_gold']:.4f} (n={b['n']})\n")

            if res.get("auc_separation"):
                f.write("  auc separation:\n")
                for tau, auc_val in res["auc_separation"].items():
                    if auc_val is not None:
                        f.write(f"    tau={tau}: auc={auc_val:.4f}\n")
                    else:
                        f.write(f"    tau={tau}: n/a\n")
            f.write("\n")

        f.write("=" * 70 + "\n")
        f.write("end of report\n")

    print(f"[pass] report written to {report_path}")

    # scatter plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        method_scores = [
            ("apd", apd_scores_raw),
            ("wc_js", wc_scores_js),
            ("wc_mass", wc_scores_mass),
        ]

        for method_key, score_dict in method_scores:
            if not score_dict:
                continue

            common = sorted(set(score_dict.keys()) & set(gold_labels.keys()))
            x = [gold_labels[w] for w in common]
            y = [score_dict[w] for w in common]
            colors = ["tab:blue" if gold_labels[w] > 0 else "tab:gray" for w in common]

            fig, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(x, y, c=colors, alpha=0.6, s=20)
            ax.set_xlabel("gold degree (alpha)")
            ax.set_ylabel(f"{method_key} score")
            ax.set_title(f"{method_key} score vs gold degree")

            fig_path = os.path.join(config.FIGURES_DIR, f"{method_key}_scatter.png")
            fig.savefig(fig_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"[info] figure saved to {fig_path}")

    except ImportError:
        print("[warn] matplotlib not available, skipping plots")

    print("\n" + "=" * 50)
    print("summary:")
    for method_key, res in results.items():
        print(f"  {res['method']}: rho={res['spearman_rho']:.4f} "
              f"(p={res['spearman_pval']:.2e})")
    print("=" * 50)


if __name__ == "__main__":
    main()
