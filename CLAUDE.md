# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- **Conda environment**: `sshift` (activate with `conda activate sshift`)
- **Dependencies**: `numpy`, `torch`, `scipy`, `sklearn`, `transformers`, `tqdm`, `matplotlib`
- **Python**: No package manager config (requirements.txt/pyproject.toml); install deps manually

## Running the Pipeline

Each step is a standalone script run in order:

```bash
conda activate sshift
python 01_select_targets.py
python 02_inject_amelioration.py
python 03_extract_embeddings.py   # GPU-intensive
python 04_compute_apd.py
python 05_word_confusion.py
python 06_evaluate.py
```

Run the full pipeline on a cluster:
```bash
# Interactive GPU session
srun -p lee-interactive --gres=gpu:1 --mem=60gb -n 2 --time=24:00:00 bash run_all.sh

# Or as a batch job
sbatch submit_pipeline.sbatch
```

There are no tests.

## Architecture

This is a 6-step research pipeline for a **synthetic semantic change discovery benchmark**. It measures how well NLP methods detect artificial word meaning shifts (amelioration — injecting positive sentiment).

### Data Flow

```
Corpus (T0: 2011-13, T1: 2017)
    → [01] word_list.json          (200 target nouns + 2 controls each)
    → [02] synthetic_dataset.jsonl (corpus with injected edits at probability α)
    → [03] embeddings/*.pkl        (contextual BERT embeddings per word/slice)
    → [04] scores_apd.json         (APD scores per word)
    → [05] scores_wc.json          (Word Confusion scores + confusion_classifier.pt)
    → [06] report.txt, scores.csv, figures (evaluation vs gold labels α)
```

All outputs go to `outputs/` (gitignored). Corpus lives at `/share/lee/semantic_shift_project/laerdon/` (cluster storage).

### Key Design Decisions

- **Two methods compared**: APD (Average Pairwise Distance between embeddings) vs Word Confusion (JS divergence from a trained sentiment classifier)
- **Three word categories**: targets (edited), no-change controls (unedited), sham controls (neutral edits via `SHAM_SWAPS`)
- **Embeddings**: Average of last 4 BERT layers (`bert-base-uncased`), extracted per time slice
- **Edit grading**: α parameter controls edit injection probability (0.0–1.0), used as gold label in evaluation

### Central Config (`config.py`)

All paths, model names, and hyperparameters live here. Key parameters:
- `TARGET_POS = "NOUN"`, `NUM_TARGETS = 200`, `NUM_CONTROLS_PER_TARGET = 2`
- `MIN_COUNT_PER_SLICE = 50`, `MAX_FREQ_RANK = 500`
- `EDIT_WINDOW_K = 5` (context window for edits), `MAX_CONTEXTS_PER_WORD = 200`
- `WC_EPOCHS = 10`, `WC_LR = 2e-4`, `WC_BATCH_SIZE = 32`

### Lexicons (`lexicons.py`)

- `AMELIORATION_SWAPS`: negative→positive word substitutions (e.g., `"bad"→"good"`)
- `SHAM_SWAPS`: synonym substitutions with no sentiment change
- `POSITIVE_FEATURE_WORDS` / `NEGATIVE_FEATURE_WORDS`: 52 curated words for training the confusion classifier
