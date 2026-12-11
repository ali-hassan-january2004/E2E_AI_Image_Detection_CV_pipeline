from .utils import load_json, read_csv, save_json


def run():
    res = read_csv("deep_results.csv")
    best = res[res.split == "val"].sort_values("auc").model.iloc[-1]  # validation only
    save_json(dict(model=best, threshold=load_json("thresholds.json")[best]), "final.json")
    print("Final model:", best)
    print(res[res.model == best].round(4))


if __name__ == "__main__":
    run()
