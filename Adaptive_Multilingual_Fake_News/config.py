"""Central configuration for the Adaptive Multilingual Fake News Verification prototype."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
EVIDENCE_DIR = DATASET_DIR / "evidence"
SAMPLE_DATASET = DATASET_DIR / "sample_dataset.csv"
EVIDENCE_CORPUS = EVIDENCE_DIR / "evidence_corpus.csv"
SOURCES_FILE = DATASET_DIR / "sources.csv"
ARTIFACT_DIR = ROOT / "artifacts"
OUTPUT_DIR = ROOT / "outputs"
EVAL_DIR = OUTPUT_DIR / "evaluation"
SHOT_DIR = OUTPUT_DIR / "screenshots"

SEED = 42
LABELS = ["Authentic", "Misleading", "Fabricated"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
LANGUAGES = ["en", "ta"]

# ---- dataset ---------------------------------------------------------------
GROUPS_PER_LANGUAGE = 100          # each group = 1 authentic + 1 misleading + 1 fabricated record
EVIDENCE_WITHHELD_RATE = 0.12      # groups whose verification passage is absent from the corpus
EVIDENCE_LATE_RATE = 0.10          # groups whose verification passage is dated AFTER the article
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}   # partitioned by group_id

# ---- encoder ---------------------------------------------------------------
# "compact"  : XLM-RoBERTa *architecture* (HF XLMRobertaModel), small, randomly initialised,
#              character-level vocabulary -> runs on CPU, no downloads (used for all reported runs).
# "pretrained": loads `xlm-roberta-base` weights + SentencePiece tokenizer from the HF hub
#              (needs internet; NOT executed in the report's environment).
ENCODER_MODE = "compact"
PRETRAINED_NAME = "xlm-roberta-base"
MAX_LEN = 256
D_MODEL = 64
N_LAYERS = 2
N_HEADS = 4
FFN_DIM = 128
FUSION_DIM = 64
DROPOUT = 0.2

# ---- training --------------------------------------------------------------
EPOCHS = 25
BATCH_SIZE = 32
LR = 2e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 6
EVAL_SEEDS = [42, 7, 21]

# ---- evidence pipeline -----------------------------------------------------
TOP_K = 3
REL_FLOOR = 0.15      # relevance below this => passage carries no verdict
REL_FULL = 0.45       # relevance at/above this => passage is fully "on topic"
