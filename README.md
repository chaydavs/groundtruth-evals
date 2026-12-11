# GroundTruth — do agents lose money and context?

Agents don't fail in demos. They fail when messy documents become ground
truth: duplicate invoice lines, cases billed as units, prices quietly raised,
items missing, counts that don't match. GroundTruth plants those failures in
a synthetic restaurant world where the true answer is known exactly, then
scores agents in dollars. No judge opinion for the main numbers.

This is the weekend MVP: world generator + extract and reconcile suites
(30 cases each) + deterministic scorers + mock agents + stubbed real-model
adapters. Decide / handoff / escalate suites come in week 2 (see
`../project-2-proposal.md`).

## Run it (free, no API keys)

```bash
cd groundtruth
python3 run_demo.py                          # first results table + sample case
python3 -m unittest discover -s tests -v     # 13 tests
python3 -m suites.build_suites               # regenerate suites/*.jsonl
```

Python 3.10+, standard library only.

## First table (seed 42, mock agents)

| suite | agent | exact | mean $ error | notes |
|---|---|---|---|---|
| extract | mock-naive | 33% | $111.54 | trusts invoice, double-counts duplicates |
| extract | mock-careful | 67% | $63.70 | dedupes, still falls for unit traps |
| reconcile | mock-naive | 0% | $82.82 | pays invoice total, flags nothing |
| reconcile | mock-careful | 20% | $45.85 | catches 100% of duplicates, misses the rest |

The mocks are deliberately dumb baselines. The point: the harness already
separates "trusts documents" from "checks documents," in dollars.

## How it works

1. **Generate the world in code** (`world/generator.py`). Catalog of 12 items
   with base units, units-per-case, prices; 3 vendors; recipes for later
   suites. Seeded RNG: same seed, same cases, byte for byte.
2. **Plant discrepancies** with known dollar impact: `duplicate_line`,
   `unit_mismatch` (cases vs units), `price_change`, `missing_item`,
   `conflicting_count`. Reconcile cases cycle all five types evenly.
3. **Render messy documents** the agent sees: invoice text, purchase order,
   inventory count. Ground truth JSON stays hidden from the agent.
4. **Score deterministically** (`scoring/deterministic.py`): extraction
   precision/recall/F1 + field accuracy; reconcile dollar error +
   discrepancy precision/recall + duplicate-payment detection.
5. **One runner interface** (`agents/runner.py`): `extract(case)` and
   `reconcile(case)`. Mocks run free. Anthropic/OpenAI/Gemini adapters are
   stubs that read keys from env vars and refuse to run without explicit
   approval for paid calls. Nothing here spends money by default.

## Files

| file | what it does |
|---|---|
| `world/generator.py` | catalog, vendors, recipes, seeded case generation, planted discrepancies |
| `suites/build_suites.py` | writes `suites/extract.jsonl` + `suites/reconcile.jsonl` (30 each) |
| `scoring/deterministic.py` | extract/reconcile scorers + summary stats |
| `agents/runner.py` | model interface, 2 mock agents, stubbed API adapters, `run_suite` |
| `run_demo.py` | free demo: table + one sample case |
| `tests/test_groundtruth.py` | 13 tests: determinism, discrepancy coverage, scorer correctness, adapter guards |
| `LEARN.md` | lesson 1: the concepts, simply |

## Sample case (reconcile-000)

Invoice bills burger buns twice ($39.36 each), total due $282.12.
Planted truth: duplicate line, correct payable $242.76.
A naive agent pays $282.12 and loses $39.36. The scorer reports exactly that.

## Next steps

1. Sai reads LEARN.md, answers the 5 check questions below.
2. Hand-check 20 generated cases (proposal requirement before first real run).
3. Implement one real adapter (Claude first), approve a small paid run
   (30 cases x 2 suites, text only, a few dollars), publish first real table.
4. Week 2: decide + handoff + escalate suites, k=4 reliability.

## Check questions for Sai

1. Why does planting ground truth beat asking a judge model "was this right?"
2. An invoice says "2 case" of burger buns at $0.41. Units per case is 48.
   What is wrong, and what should the true line be?
3. The naive mock has 92% F1 on extract but loses $111/case on average.
   How can both be true? Which number would you show Marble, and why?
4. Why must the generator be seeded/deterministic before comparing models?
5. Duplicate detection is 100% for mock-careful, yet its reconcile exact
   rate is only 20%. What is it still missing?
