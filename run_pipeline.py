"""Run the modular computer-vision workflow."""
import argparse

from src.pipeline import STAGES, run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=STAGES, default="audit")
    parser.add_argument("--stop", choices=STAGES, default="package_model")
    args = parser.parse_args()
    run(args.start, args.stop)


if __name__ == "__main__":
    main()
