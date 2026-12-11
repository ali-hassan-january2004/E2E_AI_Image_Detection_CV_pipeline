import io
import json
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import config


def seed_everything(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def jpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def load_rgb(path, size=config.IMG_SIZE):
    """Identical cleaning for every image, so format and shape cannot leak the label."""
    with Image.open(path) as source:
        img = source.convert("RGB")
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((size, size), Image.Resampling.BICUBIC)
    return jpeg(img, 95)


def read_csv(name):
    path = config.OUT_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline stage first.")
    return pd.read_csv(path)


def save_json(obj, name):
    (config.OUT_DIR / name).write_text(json.dumps(obj, indent=2))


def load_json(name):
    return json.loads((config.OUT_DIR / name).read_text())
