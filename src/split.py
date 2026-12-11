from . import config
from .utils import read_csv


def run():
    df = read_csv("clean.csv")
    if not {"source", "label", "md5"}.issubset(df.columns):
        raise ValueError("Clean manifest is missing required source, label, or md5 columns.")

    df["split"] = "test_cifake"
    df.loc[df.source == "train", "split"] = "train"
    train = df[df.split == "train"]
    val_idx = train.groupby("label", group_keys=False).sample(
        frac=0.15, random_state=config.SEED
    ).index
    df.loc[val_idx, "split"] = "val"

    if not df.md5.is_unique:
        raise ValueError("Duplicate images remain in the manifest.")
    if set(df.loc[df.source == "test", "split"]) != {"test_cifake"}:
        raise ValueError("CIFAKE's original test split must remain held out.")
    df.to_csv(config.OUT_DIR / "manifest.csv", index=False)
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    run()
