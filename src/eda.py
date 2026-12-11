import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import config
from .utils import load_rgb, read_csv


def run():
    df = read_csv("clean.csv")
    counts = df.groupby(["source", "label"]).size().unstack(fill_value=0)
    print(counts)
    counts.plot.bar(figsize=(7, 4), title="CIFAKE images per original split")
    plt.tight_layout()
    plt.savefig(config.OUT_DIR / "eda_counts.png")
    plt.close()

    picks = pd.concat(
        [
            df[df.label == label].sample(min(4, int((df.label == label).sum())), random_state=config.SEED)
            for label in (0, 1)
        ]
    )
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, row in zip(axes.ravel(), picks.itertuples()):
        axis.imshow(load_rgb(row.path))
        axis.set_title("AI-generated" if row.label else "Real", fontsize=9)
    plt.tight_layout()
    plt.savefig(config.OUT_DIR / "eda_samples.png")
    plt.close()


if __name__ == "__main__":
    run()
