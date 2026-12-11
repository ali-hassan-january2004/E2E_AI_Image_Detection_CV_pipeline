import argparse

import pandas as pd
import torch
import torch.nn as nn

from . import config
from .dataset import loader
from .evaluate import metrics, predict
from .transfer import build
from .utils import device, read_csv, seed_everything


def fit(model, name, train_dl, val_dl, epochs=None, lr=3e-4):
    epochs = epochs or config.EPOCHS
    dev = device()
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    loss_fn = nn.CrossEntropyLoss()
    best, bad, history = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
            n += len(y)
        if n == 0:
            raise ValueError("Training loader returned no images.")
        sched.step()
        m = metrics(*predict(model, val_dl))
        history.append(dict(epoch=epoch, loss=total / n, val_acc=m["accuracy"], val_auc=m["auc"]))
        print(name, history[-1])
        if m["auc"] > best:
            best, bad = m["auc"], 0
            torch.save(model.state_dict(), config.OUT_DIR / f"{name}.pt")
        else:
            bad += 1
            if bad >= config.PATIENCE:
                break
    pd.DataFrame(history).to_csv(config.OUT_DIR / f"history_{name}.csv", index=False)
    return best


def run(names=tuple(config.LEARNING_RATES)):
    seed_everything()
    df = read_csv("manifest.csv")
    train_dl, val_dl = loader(df[df.split == "train"], True), loader(df[df.split == "val"])
    for name in names:
        if name not in config.LEARNING_RATES:
            raise ValueError(f"Unknown model {name!r}. Available: {', '.join(config.LEARNING_RATES)}")
        fit(build(name), name, train_dl, val_dl, lr=config.LEARNING_RATES[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(config.LEARNING_RATES))
    run(parser.parse_args().models)
