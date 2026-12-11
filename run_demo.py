"""Free demo: run both mock agents on both suites, print the first table.

Run from this directory:  python3 run_demo.py
No API keys, no money spent. Real models plug into the same interface
once Sai approves paid calls.
"""
from agents.runner import CarefulMockModel, MockModel, run_suite
from scoring.deterministic import summarize
from world.generator import generate_suite


def main() -> None:
    for suite in ("extract", "reconcile"):
        cases = generate_suite(suite, n=30, seed=42)
        print(f"\n== {suite} (30 cases, seed 42) ==")
        for model in (MockModel(), CarefulMockModel()):
            print(f"{model.name:14s}", summarize(run_suite(model, cases)))
    sample = generate_suite("reconcile", n=1, seed=42)[0]
    print("\n== sample case: reconcile-000 ==")
    print(sample.documents["invoice_text"])
    print("planted:", sample.discrepancies)
    print("truth:", sample.ground_truth)


if __name__ == "__main__":
    main()
