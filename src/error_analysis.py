from . import config
from .dataset import loader
from .evaluate import load_model, predict
from .utils import load_json, read_csv


def run():
    final = load_json("final.json")
    df = read_csv("manifest.csv")
    test = df[df.split.str.startswith("test")].reset_index(drop=True)
    _, p = predict(load_model(final["model"]), loader(test))
    test["p_ai"] = p
    test["pred"] = (p >= final["threshold"]).astype(int)
    test["correct"] = test.pred == test.label
    test.to_csv(config.OUT_DIR / "test_predictions.csv", index=False)
    print(test.groupby(["generator", "label"]).correct.mean().unstack())


if __name__ == "__main__":
    run()
