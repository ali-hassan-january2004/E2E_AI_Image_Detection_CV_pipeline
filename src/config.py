"""Shared paths and settings for the CIFAKE and Tiny-GenImage workflows."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
CIFAKE_DATA = DATA_RAW / "cifake"
TINY_GENIMAGE_DATA = DATA_RAW / "tiny_genimage"
WILD_TEST = ROOT / "data" / "external" / "wild_test"

MODELS_DIR = ROOT / "models"
CHECKPOINTS = MODELS_DIR / "checkpoints"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
OUT_DIR = DATA_INTERIM / "pipeline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASSES = ["real", "ai"]
CLASS_TO_INDEX = {"REAL": 0, "FAKE": 1}
IMAGE_SIZE = 224
IMG_SIZE = IMAGE_SIZE
BATCH_SIZE = 64
NUM_WORKERS = 0
EPOCHS = 8
PATIENCE = 3
PRETRAINED = True
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

LEARNING_RATES = {"cnn_scratch": 1e-3, "resnet18": 1e-4}
