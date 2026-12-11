import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

from . import config
from .dataset import create_tiny_genimage_validation_loader, loader
from .transfer import build
from .transforms import CORRUPTIONS
from .utils import device, load_json, read_csv, save_json


@torch.no_grad()
def predict(model, dl):
    model.eval()
    probs, labels = [], []
    for x, y in dl:
        probs += torch.softmax(model(x.to(device())).float(), 1)[:, 1].cpu().tolist()
        labels += y.tolist()
    return np.array(labels), np.array(probs)


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision=pr, recall=rc, f1=f1,
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else float("nan"))


def arch_of(name):
    return load_json("tuned.json")["arch"] if name == "tuned" else name


def load_model(name):
    model = build(arch_of(name), pretrained=False)
    model.load_state_dict(torch.load(config.OUT_DIR / f"{name}.pt", map_location=device()))
    return model.to(device()).eval()


def trained_models():
    names = [*config.LEARNING_RATES, "tuned"]
    return [n for n in names if (config.OUT_DIR / f"{n}.pt").exists()]


def run():
    df = read_csv("manifest.csv")
    cifake_test = df[df.split == "test_cifake"]
    subset = cifake_test.sample(min(2000, len(cifake_test)), random_state=config.SEED)
    rows, robust, thresholds = [], [], {}
    names = trained_models()
    if not names:
        raise FileNotFoundError(f"No trained checkpoints found in {config.OUT_DIR}.")
    tiny_loader = create_tiny_genimage_validation_loader()

    for name in names:
        model = load_model(name)
        y, p = predict(model, loader(df[df.split == "val"]))
        fpr, tpr, th = roc_curve(y, p)
        thresholds[name] = float(min(1.0, th[np.argmax(tpr - fpr)]))  # validation only
        for split in ["val", "test_cifake"]:
            y, p = predict(model, loader(df[df.split == split]))
            rows.append(dict(model=name, split=split, **metrics(y, p, thresholds[name])))

        model.eval()
        tiny_labels, tiny_probs, tiny_generators = [], [], []
        with torch.no_grad():
            for batch in tiny_loader:
                logits = model(batch["image"].to(device())).float()
                tiny_probs.extend(torch.softmax(logits, 1)[:, 1].cpu().tolist())
                tiny_labels.extend(batch["label"].tolist())
                tiny_generators.extend(batch["generator"].tolist())
        tiny_labels = np.asarray(tiny_labels)
        tiny_probs = np.asarray(tiny_probs)
        tiny_generators = np.asarray(tiny_generators)
        rows.append(
            dict(
                model=name,
                split="tiny_external_validation",
                **metrics(tiny_labels, tiny_probs, thresholds[name]),
            )
        )
        generator_rows = []
        for generator in np.unique(tiny_generators):
            mask = tiny_generators == generator
            generator_rows.append(
                dict(
                    model=name,
                    generator=int(generator),
                    count=int(mask.sum()),
                    **metrics(tiny_labels[mask], tiny_probs[mask], thresholds[name]),
                )
            )
        pd.DataFrame(generator_rows).to_csv(
            config.OUT_DIR / f"tiny_generators_{name}.csv", index=False
        )

        for corruption, fn in CORRUPTIONS.items():
            y, p = predict(model, loader(subset, corrupt=fn))
            robust.append(dict(model=name, corruption=corruption,
                               accuracy=metrics(y, p, thresholds[name])["accuracy"]))
    pd.DataFrame(rows).to_csv(config.OUT_DIR / "deep_results.csv", index=False)
    pd.DataFrame(robust).to_csv(config.OUT_DIR / "robustness.csv", index=False)
    save_json(thresholds, "thresholds.json")
    print(pd.DataFrame(rows).round(4))


if __name__ == "__main__":
    run()
