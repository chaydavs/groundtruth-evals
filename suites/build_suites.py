"""Write the case suites to JSONL. Run: python3 -m suites.build_suites"""
import json
from pathlib import Path

from world.generator import generate_suite

HERE = Path(__file__).parent


def main(n: int = 30, seed: int = 42) -> None:
    for suite in ("extract", "reconcile"):
        cases = generate_suite(suite, n=n, seed=seed)
        path = HERE / f"{suite}.jsonl"
        with path.open("w") as f:
            for case in cases:
                f.write(case.to_json() + "\n")
        print(f"{suite}: {len(cases)} cases -> {path}")


if __name__ == "__main__":
    main()
