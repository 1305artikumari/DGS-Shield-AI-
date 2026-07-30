"""Command-line prediction utility for the production model."""

import argparse

from src.inference import ModelRepository


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domains", nargs="+", help="One or more domains to classify")
    parser.add_argument("--model", help="Optional trained model key")
    args = parser.parse_args()

    repository = ModelRepository()
    results = repository.predict(args.domains, args.model)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
