# AGENTS.md

## Cursor Cloud specific instructions

### Overview

This is a Python NLP research pipeline ("Synthetic Amelioration Benchmark") for evaluating semantic change detection methods. It consists of 6 sequential steps (`01_select_targets.py` through `06_evaluate.py`) orchestrated by `run_all.sh`.

### Dependencies

Required Python packages (no `requirements.txt` exists in-repo): `torch`, `transformers`, `numpy`, `scipy`, `scikit-learn`, `tqdm`, `matplotlib`. Install with:

```
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip3 install transformers numpy scipy scikit-learn tqdm matplotlib
```

Use the CPU PyTorch wheel unless a CUDA GPU is available in the environment.

### Linting

No linting config exists in the repo. Use `ruff check .` to lint. There are 3 pre-existing warnings (unused imports/variables) that are part of the original codebase.

### Data paths

All data paths are hardcoded in `config.py` to HPC cluster locations under `/share/lee/...`. To run the pipeline in this environment, create the directory tree and populate it with synthetic JSONL test data (tokenized + POS-tagged). See the test-data generation approach used during initial setup for reference:

- `/share/lee/.../processed_bert-base-uncased/tokenized_all.jsonlist` -- one JSON object per line with keys `id`, `tokens`, `text`, `source`
- `/share/lee/.../processed_bert-base-uncased/pos_tagged_all.jsonlist` -- one JSON object per line with keys `id`, `pos_tags`, `aligned`

The synthetic data needs 2000+ unique words (to exceed `MAX_FREQ_RANK=500`) and 200k+ lines to ensure enough NOUN-tagged words meet the `MIN_COUNT_PER_SLICE=50` threshold per time period.

### Running the pipeline

```bash
sudo mkdir -p /share && sudo chown -R ubuntu:ubuntu /share
# generate synthetic data (see setup session), then:
python3 01_select_targets.py
python3 02_inject_amelioration.py
python3 03_extract_embeddings.py   # downloads bert-base-uncased on first run (~440MB)
python3 04_compute_apd.py
python3 05_word_confusion.py
python3 06_evaluate.py
```

Step 3 (embedding extraction) takes ~7 minutes on CPU with synthetic data. The fine-tuned BERT checkpoint is not available locally; the code gracefully falls back to the pretrained `bert-base-uncased` model from HuggingFace Hub.

### Key gotchas

- The `/share` directory does not exist by default and requires `sudo` to create.
- Step 1 will produce 0 candidates if the synthetic vocabulary is too small -- ensure 2000+ unique words so nouns fall outside the top-500 frequency filter.
- Step 3 downloads the BERT model on first run; subsequent runs reuse cached weights in `~/.cache/huggingface/`.
- Output files go to `/share/lee/semantic_shift_project/laerdon/confusion/outputs/`.
