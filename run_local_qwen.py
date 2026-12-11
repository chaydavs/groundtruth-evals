"""Run GroundTruth on a local open-weight model (free). Examples:
  # Ollama (Mac or Linux):
  ollama pull qwen2.5:7b && ollama serve
  python3 run_local_qwen.py --model qwen2.5:7b --n 10
  # llama.cpp server:
  llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf -c 2048 -t 4 --port 8080
  python3 run_local_qwen.py --model qwen2.5-0.5b --base-url http://127.0.0.1:8080 --api-style openai --n 10
"""
import argparse, json, statistics, time
from pathlib import Path
from agents.runner import CarefulMockModel, MockModel, OllamaModel, run_suite
from scoring.deterministic import summarize
from world.generator import generate_suite

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:1.5b")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--api-style", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="results/qwen-local-run.json")
    a = ap.parse_args()
    model = OllamaModel(a.model, a.base_url, a.api_style)
    results = {"model": a.model, "base_url": a.base_url, "api_style": a.api_style, "n_per_suite": a.n, "suites": {}}
    for suite in ("extract", "reconcile"):
        cases = generate_suite(suite, n=a.n, seed=42)
        entry = {}
        for m in (MockModel(), CarefulMockModel()):
            entry[m.name] = summarize(run_suite(m, cases))
        t0 = time.time()
        scores = run_suite(model, cases)
        entry[model.name] = summarize(scores)
        entry["per_case"] = [{"case_id": c.case_id, **s} for c, s in zip(cases, scores)]
        entry["wall_s"] = round(time.time() - t0, 2)
        results["suites"][suite] = entry
        print(suite, json.dumps({k: v for k, v in entry.items() if k != "per_case"}))
    lat = model.stats["latencies_s"]
    results["stats"] = {**model.stats, "mean_latency_s": round(statistics.mean(lat), 2) if lat else None,
                        "median_latency_s": round(statistics.median(lat), 2) if lat else None}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("stats", json.dumps(results["stats"])); print("wrote", out)

if __name__ == "__main__":
    main()
