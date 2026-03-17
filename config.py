import os

SEED = 42

CORPUS_ROOT = "/share/lee/semantic_shift_project/laerdon/semantic-change-discovery-emnlp2025-internal/data/LiverpoolFC"
CLEAN_CORPUS = os.path.join(CORPUS_ROOT, "clean", "all.jsonlist")
PROCESSED_DIR = os.path.join(CORPUS_ROOT, "processed_bert-base-uncased")
TOKENIZED_FILE = os.path.join(PROCESSED_DIR, "tokenized_all.jsonlist")
LEMMATIZED_FILE = os.path.join(PROCESSED_DIR, "lemmatized_all.jsonlist")
POS_TAGGED_FILE = os.path.join(PROCESSED_DIR, "pos_tagged_all.jsonlist")

WORK_DIR = "/share/lee/semantic_shift_project/laerdon/confusion"
OUTPUT_DIR = os.path.join(WORK_DIR, "outputs")
EMBEDDINGS_DIR = os.path.join(OUTPUT_DIR, "embeddings")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

MODEL_NAME = "bert-base-uncased"
FINETUNED_MODEL_DIR = (
    "/share/lee/semantic_shift_project/laerdon/"
    "semantic-change-discovery-emnlp2025-internal/"
    "models/liverpoolfc__finetuned__bert-base-uncased/checkpoint-48812"
)

T0_SOURCE = "period_2011-13"
T1_SOURCE = "period_2017"

MIN_COUNT_PER_SLICE = 50
MAX_FREQ_RANK = 500
TARGET_POS = "NOUN"
NUM_TARGETS = 200
NUM_CONTROLS_PER_TARGET = 2

EDIT_WINDOW_K = 5
MAX_CONTEXTS_PER_WORD = 200

APD_SAMPLE_M = 100
APD_RESAMPLES_R = 10

WC_NUM_FEATURE_WORDS = 50
WC_BATCH_SIZE = 32
WC_EPOCHS = 10
WC_LR = 2e-4

EMB_BATCH_SIZE = 16
EMB_MAX_SEQ_LEN = 512
