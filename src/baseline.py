import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .utils import load_rgb, read_csv


def features(path):
    a = np.asarray(load_rgb(path, 128), dtype=np.float32) / 255
    colour = np.concatenate([np.histogram(a[..., c], bins=32, range=(0, 1), density=True)[0]
                             for c in range(3)])
    gray = a.mean(axis=2)
    gradient_y, gradient_x = np.gradient(gray)
    magnitude = np.hypot(gradient_x, gradient_y)
    orientation = np.mod(np.arctan2(gradient_y, gradient_x), np.pi)
    bin_index = np.floor(orientation * (9 / np.pi)).astype(np.int32)
    bin_index = np.clip(bin_index, 0, 8)
    shape = []
    for top in range(0, 128, 8):
        for left in range(0, 128, 8):
            cell_bins = bin_index[top:top + 8, left:left + 8].ravel()
            cell_magnitude = magnitude[top:top + 8, left:left + 8].ravel()
            histogram = np.bincount(cell_bins, weights=cell_magnitude, minlength=9)
            shape.extend(histogram / (np.linalg.norm(histogram) + 1e-6))
    shape = np.asarray(shape)
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    yy, xx = np.indices(spec.shape)
    r = np.hypot(yy - 64, xx - 64).astype(int)
    counts = np.bincount(r.ravel())
    radial = (np.bincount(r.ravel(), spec.ravel()) / np.maximum(counts, 1))[:64]
    return np.concatenate([colour, shape, radial])


def run():
    df = read_csv("manifest.csv")
    sets, X = {}, {}
    for split, n in [("train", 8000), ("val", 2000), ("test_cifake", 2000)]:
        d = df[df.split == split]
        sets[split] = d.sample(min(n, len(d)), random_state=config.SEED)
        X[split] = np.array([features(path) for path in sets[split].path])

    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)),
        "random_forest": RandomForestClassifier(300, n_jobs=-1, random_state=config.SEED),
        "hist_gb": HistGradientBoostingClassifier(random_state=config.SEED),
    }
    rows = []
    for name, model in models.items():
        model.fit(X["train"], sets["train"].label)
        for split in ["val", "test_cifake"]:
            p, y = model.predict_proba(X[split])[:, 1], sets[split].label
            rows.append(dict(model=name, split=split, accuracy=accuracy_score(y, p >= 0.5),
                             f1=f1_score(y, p >= 0.5), auc=roc_auc_score(y, p)))
        dump(model, config.OUT_DIR / f"{name}.joblib")
    out = pd.DataFrame(rows)
    out.to_csv(config.OUT_DIR / "baseline_results.csv", index=False)
    print(out)


if __name__ == "__main__":
    run()
