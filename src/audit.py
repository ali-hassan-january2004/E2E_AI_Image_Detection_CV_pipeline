import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from . import config
from .dataset import index_images
from .utils import save_json


def _check(path: str) -> tuple[str | None, int | None, int | None]:
    try:
        data = Path(path).read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        return hashlib.md5(data).hexdigest(), width, height
    except (OSError, ValueError, Image.DecompressionBombError):
        return None, None, None


def run():
    df = index_images()
    with ThreadPoolExecutor(8) as ex:
        df[["md5", "width", "height"]] = pd.DataFrame(list(ex.map(_check, df.path)), index=df.index)
    duplicates = int(df.dropna(subset=["md5"]).md5.duplicated().sum())
    clean = df.dropna(subset=["md5"]).drop_duplicates("md5")
    clean = clean[clean[["width", "height"]].min(axis=1) >= 32]
    report = dict(
        total=len(df),
        corrupt=int(df.md5.isna().sum()),
        duplicates=duplicates,
        below_32px=int((df[["width", "height"]].min(axis=1) < 32).sum()),
        kept=len(clean),
    )
    clean.to_csv(config.OUT_DIR / "clean.csv", index=False)
    save_json(report, "audit_report.json")
    print(report)


if __name__ == "__main__":
    run()
