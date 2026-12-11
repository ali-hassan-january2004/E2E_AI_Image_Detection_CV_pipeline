import pandas as pd

from . import config
from .dataset import loader
from .train import fit
from .transfer import build
from .utils import read_csv, save_json, seed_everything


def run():
    seed_everything()
    df = read_csv("manifest.csv")
    train, val = df[df.split == "train"], df[df.split == "val"]
    arch = "resnet18"
    small_train = train.sample(min(4000, len(train)), random_state=config.SEED)
    small_val = val.sample(min(1500, len(val)), random_state=config.SEED)

    candidates = [
        {"lr": 3e-4, "batch_size": 32},
        {"lr": 1e-4, "batch_size": 32},
        {"lr": 1e-4, "batch_size": 64},
    ]
    results = []
    for index, params in enumerate(candidates):
        trial_name = f"trial_{index}"
        score = fit(
            build(arch),
            trial_name,
            loader(small_train, True, params["batch_size"]),
            loader(small_val, batch_size=params["batch_size"]),
            epochs=min(3, config.EPOCHS),
            lr=params["lr"],
        )
        results.append({**params, "val_auc": score})

    pd.DataFrame(results).to_csv(config.OUT_DIR / "tuning_trials.csv", index=False)
    best = max(results, key=lambda result: result["val_auc"])
    fit(
        build(arch),
        "tuned",
        loader(train, True, best["batch_size"]),
        loader(val, batch_size=best["batch_size"]),
        lr=best["lr"],
    )
    save_json(dict(arch=arch, **best), "tuned.json")


if __name__ == "__main__":
    run()
