import argparse
from importlib import import_module

STAGES = [
    "audit",
    "eda",
    "split",
    "baseline",
    "train",
    "tune",
    "evaluate",
    "select_final",
    "error_analysis",
    "gradcam",
    "package_model",
]


def run(start="audit", stop="package_model"):
    for name in STAGES[STAGES.index(start): STAGES.index(stop) + 1]:
        print(f"=== {name} ===")
        import_module(f".{name}", __package__).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=STAGES, default="audit")
    parser.add_argument("--stop", choices=STAGES, default="package_model")
    args = parser.parse_args()
    run(args.start, args.stop)
