"""Shared paths and pipeline settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
WILD_TEST = ROOT / "data" / "external" / "wild_test"

MODELS_DIR = ROOT / "models"
CHECKPOINTS = MODELS_DIR / "checkpoints"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

SEED = 42
CLASSES = ["real", "ai"]            # index 0 = real, 1 = ai
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# GenImage settings (folder names must match your downloaded copy)
TRAIN_GENERATOR = "stable_diffusion_v1_4"
UNSEEN_GENERATORS = ["midjourney", "adm", "glide", "biggan", "vqdm", "wukong", "stable_diffusion_v1_5"]
IMAGES_PER_GENERATOR = 20_000       # subset size per generator (real + ai combined)

BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
