"""End-to-end workflow entry point (fill in as stages are implemented)."""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="small subset / few epochs for quick checks")
    args = parser.parse_args()
    print(f"Pipeline stub. fast={args.fast}")
    # TODO: audit -> split -> baseline -> cnn -> transfer -> tune -> evaluate -> select -> package


if __name__ == "__main__":
    main()
