"""Configuration for the Synthetic-LSC benchmark."""
import os

SEED = 42

# Synthetic-LSC data directories
_REPO_DIR = os.path.dirname(__file__)
SYNTHETIC_LSC_DIR = os.path.join(_REPO_DIR, "Synthetic-LSC_pipeline", "domain", "psychology")

SENTIMENT_ALL_YEAR_DIR = os.path.join(SYNTHETIC_LSC_DIR, "1_sentiment", "output", "all-year")
INTENSITY_ALL_YEAR_DIR = os.path.join(SYNTHETIC_LSC_DIR, "2_intensity", "output", "all-year")
BREADTH_ALL_YEAR_DIR   = os.path.join(SYNTHETIC_LSC_DIR, "3_breadth",   "output", "unique_all-year")

# Target words (underscore = multi-word phrase, maps to "mental health" etc.)
TARGET_WORDS = [
    "abuse", "anxiety", "depression",
    "mental_health", "mental_illness", "trauma",
]

# Axes and the variation column names in their respective CSVs.
# Baseline for all axes is the "baseline" column from the sentiment CSV.
# Breadth has a single variation type drawn from the "sentence" column.
AXIS_VARIATIONS = {
    "sentiment": ["positive", "negative"],          # cols: positive_variation, negative_variation
    "intensity": ["high_intensity", "low_intensity"],
    "breadth":   ["breadth"],                       # synthetic breadth sentences
}

# Alpha mixing levels (analogous to injection probability α in the original pipeline)
ALPHA_LEVELS = [round(i * 0.1, 1) for i in range(11)]  # [0.0, 0.1, ..., 1.0]

# Size of the mixed T1 pool sampled at each alpha level
BENCHMARK_T1_SIZE = 200

# Outputs
BENCHMARK_OUTPUT_DIR  = os.path.join(_REPO_DIR, "outputs", "benchmark")
BENCHMARK_EMBEDDINGS_DIR = os.path.join(BENCHMARK_OUTPUT_DIR, "embeddings")
BENCHMARK_FIGURES_DIR = os.path.join(BENCHMARK_OUTPUT_DIR, "figures")

# BERT
MODEL_NAME       = "bert-base-uncased"
EMB_BATCH_SIZE   = 16
EMB_MAX_SEQ_LEN  = 512
MAX_CONTEXTS_PER_WORD = 500

# APD
APD_SAMPLE_M   = 100
APD_RESAMPLES_R = 10

# Word Confusion classifier
WC_BATCH_SIZE = 32
WC_EPOCHS     = 10
WC_LR         = 2e-4
