# GroundTruth local Qwen run (free, VM)

Date: 2026-12-11. No paid calls, no GitHub push.

## Setup actually used

- VM: 4 CPU (shared), 7.8 GiB RAM total, only ~313–573 MiB available at start, no GPU.
- Ollama route abandoned: the Linux tarball is 1,603 MB and downloaded at ~2.4 MB/s (~11 min), before any model pull. Too slow for this box.
- Used llama.cpp prebuilt instead: build b12774, `llama-b12774-bin-ubuntu-x64.tar.gz` (23 MB), user-space in `~/.local/llama.cpp/`.
- Model: **Qwen2.5-0.5B-Instruct GGUF Q4_K_M**, 469 MB on disk (`~/.local/models/qwen2.5-0.5b-instruct-q4_k_m.gguf`), served by `llama-server -c 1536 -t 4 --parallel 1`. Server RSS peaked ~640 MB.
- Why not qwen2.5:1.5b first: a 1.5B Q4 model is roughly 1 GB of weights alone, against ~0.3–0.6 GiB available RAM. It would swap-thrash or OOM next to everything else on this VM. 0.5B was the largest model that fits honestly here. On Sai's Mac, run 7B/14B (commands below).
- Adapter: `OllamaModel` in `agents/runner.py` — same `Model` interface, temperature 0, JSON-only prompts, robust JSON parsing (`parse_json_loose`: fences, prose, trailing commas), parse/HTTP failures counted, per-call latency logged. `api_style="ollama"` for Ollama, `api_style="openai"` for llama-server. Runner: `run_local_qwen.py`. Raw data: `results/qwen-local-run.json`.
- Tests: 21/21 pass (13 original + 8 new JSON-parsing/adapter tests).

## Results: first 10 extract + 10 reconcile (seed 42)

| suite | agent | exact | mean $ error | max $ error | other |
|---|---|---|---|---|---|
| extract | mock-naive | 30% | $94.92 | $336.80 | F1 0.922 |
| extract | mock-careful | 70% | $94.12 | $630.24 | F1 1.000 |
| extract | **qwen2.5-0.5b local** | 30% | **$237.52** | $1,465.28 | F1 0.927, field acc 0.948 |
| reconcile | mock-naive | 0% | $76.41 | $350.40 | flag recall 0.0, dup detection 0% |
| reconcile | mock-careful | 20% | $37.43 | $128.80 | flag recall 0.2, dup detection 100% |
| reconcile | **qwen2.5-0.5b local** | 0% | **$270.05** | $626.60 | flag recall 0.1, dup detection 50% |

Speed: 20 calls, mean **17.97 s/case**, median 15.45 s/case (extract wall 206 s, reconcile wall 153 s). That is VM CPU contention, not the model alone; expect seconds-per-case on a Mac.
Reliability of format: **0 parse failures, 0 HTTP failures** in 20 calls. The JSON harness works; the 0.5B model's arithmetic/reasoning is the failure.

## Failure examples (the useful part)

- extract-005: predicted total $2,930.56 vs true $1,465.28 — exactly double. F1 0.909, field accuracy 1.0, yet $1,465.28 error. High F1 hiding dollar damage is the GroundTruth thesis in one case.
- extract-003 / extract-009: duplicate lines kept despite explicit dedupe instruction ($146.40 / $336.80 errors, precision 0.833).
- reconcile-009 / reconcile-004: $626.60 / $609.68 dollar error, flag precision and recall both 0 — wrong payable and no discrepancy named.
- reconcile-006: flagged the right discrepancy (recall 1.0) but still $507.56 off on payable. Naming the problem is not fixing the money.
- Duplicate detection 50% (1 of 2 planted duplicate cases in the subset), vs mock-careful's dumb exact-match dedupe at 100%. A 0.5B LLM is worse than 10 lines of deterministic code at this task. That is a finding, not an embarrassment: it sets the bar bigger models must clear.

Honest read: Qwen2.5-0.5B is too small for reconcile arithmetic. The pipeline (generator → prompt → JSON parse → deterministic dollar scoring → mock comparison) is proven end to end for free. Next run should be Qwen2.5 7B/14B on the Mac, same 10+10 subset, then full 30+30 with k=4.

## Reproduce on Sai's Mac (bigger Qwen, free)

```bash
# Install Ollama (once): https://ollama.com/download  (or: brew install ollama)
ollama pull qwen2.5:7b        # ~4.7 GB; use qwen2.5:14b (~9 GB) if RAM allows, qwen2.5:1.5b (~1 GB) as the small rung
ollama serve                  # leave running in a terminal

cd groundtruth
python3 -m unittest discover -s tests -v
python3 run_local_qwen.py --model qwen2.5:7b --n 10
python3 run_local_qwen.py --model qwen2.5:14b --n 30   # full suites once 7B looks sane
```

Ladder to report: 0.5B (this run) → 1.5B → 7B → 14B, same seed-42 cases, same scorer. Dollar error vs model size is the chart.

VM reproduce (what ran here):

```bash
mkdir -p ~/.local/llama.cpp ~/.local/models && cd ~/.local/llama.cpp
curl -fsSL -o llama.tgz https://github.com/ggml-org/llama.cpp/releases/download/b12774/llama-b12774-bin-ubuntu-x64.tar.gz
tar xzf llama.tgz   # ownership warnings are harmless user-space noise
curl -fsSL -o ~/.local/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
~/.local/llama.cpp/llama-b12774/llama-server -m ~/.local/models/qwen2.5-0.5b-instruct-q4_k_m.gguf -c 1536 -t 4 --parallel 1 --host 127.0.0.1 --port 8080 --no-webui
cd ~/workspace/agent-evals/groundtruth
python3 run_local_qwen.py --model qwen2.5-0.5b-instruct-q4_k_m --base-url http://127.0.0.1:8080 --api-style openai --n 10
```

## Flaw-hunting: from benchmark to per-company evidence packs

Generic submissions say "I built an eval harness." Sai's edge is: **"I found a real, reproducible flaw in your kind of system, here is what it costs, here is the fix I would build."** GroundTruth findings become evidence packs like this:

### What an evidence pack contains (one per target company)

1. **One reproducible failure, minimal case.** A single seeded case anyone can rerun: documents in, agent output, planted truth, dollar impact. Example shape from this run: "invoice bills burger buns twice; agent pays both; $39.36 lost; rerun: seed 42, reconcile-000." Minimal means no argument about whether it happened.
2. **Rate over runs, not an anecdote.** Same suite, k=4 repeats per case, temperature fixed: "duplicate-payment rate 50% (1/2 cases, 4 runs each), mean dollar error $270/case, exact rate 0%." A rate with a denominator is evidence; a screenshot is a story. Report pass^k-style consistency: how often the agent is right every time, not just on average.
3. **Failure taxonomy with counts.** Duplicate kept, unit trap missed, right flag wrong payable, silent overpay. Each class counted over the suite, each with one minimal example. Companies hire the person who already mapped their failure classes.
4. **Dollar translation to their world.** Per-case error × their volume: "at 150 restaurants ordering weekly, a $39 duplicate class at even 2% incidence is ~$6k/month leaking." Clearly labeled as an estimate from synthetic data, never claimed as their actual loss.
5. **The fix, scoped.** Deterministic guardrail (exact-duplicate check), reconciliation rule, escalation threshold, eval gate in CI. One paragraph, buildable in a trial week. This converts "found a flaw" into "worth a hire."
6. **Rerun instructions.** Seed, suite version, model, temperature, scorer. If they cannot reproduce it, it does not count.

### Per-company angle

- **Marble** (restaurant agents, ground truth from invoices/recipes, evals from operator workflows): the reconcile suite *is* their problem. Pack leads with duplicate/unit/price-change dollar errors and the deterministic-guardrail fix. Their posting asks for exactly this; the pack proves Sai already does it.
- **Totem** (agent-to-agent handoffs): week-2 handoff suite — Agent A summarizes, Agent B executes from summary only; headline metric is critical-fact survival rate and the dollar gap vs full context. Pack = one handoff that drops a budget cap or unit, rate over k=4, fix = structured handoff schema + verification step.
- **Hex** (evals/monitoring for AI analytics): pack is methodology — planted ground truth vs judge opinion, judge-accuracy validation set, dollar-scored leaderboards. Flaw angle: where judge-only evals would have scored extract-005 as fine (F1 0.909, field accuracy 1.0) while $1,465 walked out.

### Private disclosure structure (how to send it)

- Send privately to a named person (founder/eng lead), never post a company's flaw publicly first. Subject names the finding, not Sai: "Reproducible duplicate-payment failure in invoice agents ($39/case, seeded)".
- Body order: one-line finding → minimal reproducible case → rate over runs → dollar translation (labeled estimate) → fix sketch → offer: "happy to run this against your agent or build the guardrail as a trial." Resume/link last, one line.
- Honesty guardrails: synthetic data is labeled synthetic; never claim access to their systems or their actual losses; if the flaw is in a public model (like this Qwen run), say so and frame as "the class of failure your harness must catch," not "your product failed."
- Keep the full suite private until they engage; share the minimal case + method. The suite is the asset; the finding is the door-opener.
- Local/free only: all of this runs on open-weight models on Sai's Mac. No paid API calls, no spending, until a company conversation justifies it.
