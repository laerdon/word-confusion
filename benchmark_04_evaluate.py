#!/usr/bin/env python
"""Evaluate APD and Word Confusion on the Synthetic-LSC benchmark.

Results are reported separately per axis (sentiment / intensity / breadth)
and per method (APD / WC-JS / WC-mass).

Within each axis, alpha is treated as the continuous gold label (analogous
to the original pipeline), enabling Spearman rho across all (word, variation,
alpha) triples — e.g. 6 words × 2 variations × 11 alpha levels = 132 points
per axis for sentiment and intensity; 6 × 1 × 11 = 66 for breadth.

Outputs
-------
  outputs/benchmark/report.txt
  outputs/benchmark/scores.csv
  outputs/benchmark/figures/{axis}_{method}_scatter.png
"""

import os
import json
import csv
from collections import defaultdict
from itertools import product

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import benchmark_config as cfg


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate(records, score_key):
    """Full evaluation for one (axis, method) slice of records.

    records : list of dicts with "alpha" and score_key
    Returns a result dict.
    """
    alphas = np.array([r["alpha"] for r in records])
    scores = np.array([r[score_key] for r in records])

    if len(records) < 6:
        return {"error": f"only {len(records)} records"}

    rho, pval = spearmanr(scores, alphas)

    # Discovery@k  (alpha > 0 = changed)
    ranked = sorted(records, key=lambda r: r[score_key], reverse=True)
    gold   = np.array([r["alpha"] for r in ranked]) > 0
    disc   = {}
    for k in [10, 20, 50]:
        if k <= len(ranked):
            disc[k] = int(gold[:k].sum()) / k

    # AUC (binary: alpha > 0)
    y_true = (alphas > 0).astype(int)
    try:
        auc = float(roc_auc_score(y_true, scores)) if y_true.sum() > 0 and y_true.sum() < len(y_true) else None
    except Exception:
        auc = None

    # Per-word Spearman (averaged)
    per_word_rho = []
    by_word = defaultdict(list)
    for r in records:
        by_word[r["word"]].append(r)
    for word, word_recs in by_word.items():
        if len(word_recs) >= 4:
            a = [r["alpha"] for r in word_recs]
            s = [r[score_key] for r in word_recs]
            r_w, _ = spearmanr(s, a)
            per_word_rho.append(float(r_w))

    return {
        "n": len(records),
        "spearman_rho":       float(rho),
        "spearman_pval":      float(pval),
        "mean_per_word_rho":  float(np.mean(per_word_rho)) if per_word_rho else None,
        "auc":                auc,
        "discovery_at_k":     disc,
    }


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def scatter_plot(records, score_key, axis, method_label, outfile):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    by_word = defaultdict(list)
    for r in records:
        by_word[r["word"]].append(r)

    fig, axes = plt.subplots(1, len(by_word), figsize=(3 * len(by_word), 3.5),
                             sharey=True)
    if len(by_word) == 1:
        axes = [axes]

    for ax, (word, recs) in zip(axes, sorted(by_word.items())):
        by_var = defaultdict(list)
        for r in recs:
            by_var[r["variation"]].append(r)
        for var, vrecs in by_var.items():
            x = [r["alpha"] for r in vrecs]
            y = [r[score_key] for r in vrecs]
            ax.plot(x, y, marker="o", markersize=4, label=var)
        ax.set_title(word.replace("_", " "), fontsize=9)
        ax.set_xlabel("α")
        if ax is axes[0]:
            ax.set_ylabel(score_key)
        ax.legend(fontsize=7)

    fig.suptitle(f"{axis} | {method_label}", fontsize=10)
    plt.tight_layout()
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {outfile}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(cfg.BENCHMARK_OUTPUT_DIR, exist_ok=True)
    os.makedirs(cfg.BENCHMARK_FIGURES_DIR, exist_ok=True)

    apd_path = os.path.join(cfg.BENCHMARK_OUTPUT_DIR, "scores_apd.json")
    wc_path  = os.path.join(cfg.BENCHMARK_OUTPUT_DIR, "scores_wc.json")

    apd_records = load_json(apd_path) if os.path.exists(apd_path) else []
    wc_records  = load_json(wc_path)  if os.path.exists(wc_path)  else []

    axes = list(cfg.AXIS_VARIATIONS.keys())

    # Group records by axis
    apd_by_axis = defaultdict(list)
    for r in apd_records:
        apd_by_axis[r["axis"]].append(r)

    wc_by_axis = defaultdict(list)
    for r in wc_records:
        wc_by_axis[r["axis"]].append(r)

    # Evaluate
    results = {}   # results[axis][method] = eval dict
    for axis in axes:
        results[axis] = {}

        if apd_by_axis[axis]:
            results[axis]["APD"] = evaluate(apd_by_axis[axis], "apd_mean")
            scatter_plot(apd_by_axis[axis], "apd_mean", axis, "APD",
                         os.path.join(cfg.BENCHMARK_FIGURES_DIR, f"{axis}_apd_scatter.png"))

        if wc_by_axis[axis]:
            for score_key, label in [("wc_js", "WC (JS div)"), ("wc_mass", "WC (mass shift)")]:
                results[axis][label] = evaluate(wc_by_axis[axis], score_key)
            scatter_plot(wc_by_axis[axis], "wc_js", axis, "WC (JS div)",
                         os.path.join(cfg.BENCHMARK_FIGURES_DIR, f"{axis}_wc_scatter.png"))

    # --- report.txt ---
    report_path = os.path.join(cfg.BENCHMARK_OUTPUT_DIR, "report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("Synthetic-LSC Benchmark — APD vs Word Confusion\n")
        f.write("=" * 70 + "\n\n")

        for axis in axes:
            f.write(f"\n{'='*50}\nAXIS: {axis.upper()}\n{'='*50}\n")
            for method, res in results.get(axis, {}).items():
                f.write(f"\n  Method: {method}\n")
                if "error" in res:
                    f.write(f"    error: {res['error']}\n")
                    continue
                f.write(f"    n records:          {res['n']}\n")
                f.write(f"    Spearman rho:       {res['spearman_rho']:.4f}  "
                        f"(p={res['spearman_pval']:.2e})\n")
                if res["mean_per_word_rho"] is not None:
                    f.write(f"    Mean per-word rho:  {res['mean_per_word_rho']:.4f}\n")
                if res["auc"] is not None:
                    f.write(f"    AUC (alpha>0):      {res['auc']:.4f}\n")
                if res["discovery_at_k"]:
                    f.write("    Discovery@k:\n")
                    for k, v in res["discovery_at_k"].items():
                        f.write(f"      @{k}: {v:.3f}\n")

        f.write("\n" + "=" * 70 + "\nEnd of report\n")

    print(f"[pass] report → {report_path}")

    # --- scores.csv ---
    csv_path = os.path.join(cfg.BENCHMARK_OUTPUT_DIR, "scores.csv")
    # Merge APD and WC records by (axis, word, variation, alpha)
    index = {}
    for r in apd_records:
        key = (r["axis"], r["word"], r["variation"], r["alpha"])
        index.setdefault(key, {}).update({"apd_mean": r["apd_mean"], "apd_se": r.get("apd_se")})
    for r in wc_records:
        key = (r["axis"], r["word"], r["variation"], r["alpha"])
        index.setdefault(key, {}).update({"wc_js": r["wc_js"], "wc_mass": r["wc_mass"]})

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["axis", "word", "variation", "alpha",
                         "apd_mean", "apd_se", "wc_js", "wc_mass"])
        for (axis, word, var, alpha), vals in sorted(index.items()):
            writer.writerow([axis, word, var, alpha,
                             vals.get("apd_mean", ""), vals.get("apd_se", ""),
                             vals.get("wc_js", ""), vals.get("wc_mass", "")])

    print(f"[pass] scores → {csv_path}")

    # --- console summary ---
    print("\n" + "=" * 60)
    print("Summary (Spearman rho per axis × method):\n")
    print(f"  {'axis':<12} {'method':<20} {'rho':>7}  {'p':>9}  {'auc':>7}")
    print(f"  {'-'*12} {'-'*20} {'-'*7}  {'-'*9}  {'-'*7}")
    for axis in axes:
        for method, res in results.get(axis, {}).items():
            if "error" in res:
                continue
            auc_str = f"{res['auc']:.4f}" if res["auc"] is not None else "   N/A"
            print(f"  {axis:<12} {method:<20} {res['spearman_rho']:>7.4f}  "
                  f"{res['spearman_pval']:>9.2e}  {auc_str:>7}")
    print("=" * 60)


if __name__ == "__main__":
    main()
