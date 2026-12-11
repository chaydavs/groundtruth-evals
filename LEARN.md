# LEARN — Lesson 1: Ground truth, agents, and scoring in dollars

Read this before touching the code. Goal: you can explain every idea here
out loud, in your own words. If you can't defend it, it doesn't ship.

## 1. The problem in one scene

A restaurant gets an invoice. Burger buns appear twice. Cooking oil is billed
in cases but priced like gallons. One item's price went up 25% since the
purchase order. An AI agent that just "reads the invoice and pays it" loses
real money on every one of those lines.

This is your Shopify job in a new place. At Shopify, five product surfaces
reported different numbers and your job was finding which to trust. Here,
invoice, purchase order, and inventory count disagree, and the agent's job
is finding which to trust before money moves.

## 2. What an agent is (the loop)

An agent is a model in a loop: **observe → decide → act with a tool →
observe the result → repeat**, until it answers or escalates. The model is
only one part. The harness around it does context management (what the model
sees), tool execution, state (what happened so far), and failure recovery
(what happens when a tool errors or the model gets stuck).

GroundTruth's MVP agents are simple: read documents, return structured
answer. Later suites add tools and handoffs, which is where context gets
dropped. Marble's posting asks for exactly this harness work: evaluations
from real operator workflows, tracing failures, improving recovery.

## 3. Planted ground truth (the core trick)

How do you score an agent without paying humans to label answers, or asking
another model "was that right?" (a judge can be wrong, biased, or gamed)?

**You invent the world, so you know the truth.** We generate vendors, items,
and prices in code. We decide the true invoice lines. Then we deliberately
corrupt the rendered documents: duplicate a line, switch units, raise a
price. The corruption is recorded with its dollar impact. The agent sees
only the messy documents. Scoring is arithmetic against the planted truth.

This is the same instinct as your Shopify tracking audit: don't argue about
the number, build a way to check it.

Limits, say them plainly: synthetic documents are cleaner than real PDFs,
real vendors make weirder mistakes, and a model could overfit to our five
discrepancy types. Mitigations: messy rendering, hand-checked cases, a
held-out private split, and new discrepancy types over time.

## 4. Determinism and seeds

The generator uses a seeded random number generator. Seed 42 always produces
the same 60 cases, byte for byte. Why it matters:

- **Fair comparison:** every model gets identical cases.
- **Reproducibility:** a failure trace can be rerun exactly.
- **Regression testing:** when you change the scorer, old results still mean
  something.

Unseeded data would make every run a different exam. You could never tell if
the model improved or the questions got easier.

## 5. The five planted failures

| type | what happens | money lost if missed |
|---|---|---|
| duplicate_line | same line billed twice | pay twice for one delivery |
| unit_mismatch | cases vs units confused (48 buns per case) | quantity off by 48x |
| price_change | invoiced above agreed PO price | silent overcharge |
| missing_item | ordered, never delivered | pay for nothing |
| conflicting_count | shelf count < invoice claim | pay for short delivery |

These map to a failure taxonomy for the writeup: unit conversion, duplicate
detection, stale price, hallucinated items, arithmetic, over-action
(should have escalated), under-action (escalated when it was clear).

## 6. Scoring: dollars first, judge last

- **Extract:** precision (of the lines you returned, how many were real?),
  recall (of the real lines, how many did you find?), F1 (their balance),
  field accuracy (qty/unit/price right on matched lines), dollar error.
- **Reconcile:** dollar error on the payable total, discrepancy
  precision/recall, and duplicate-payment detection as its own headline.
- **Exact rate:** fully correct cases. Harsh, honest.

Notice the naive mock: 92% F1 but $111 mean dollar error. F1 counts lines;
dollars weight them. One duplicated expensive line barely dents F1 and
empties the register. **The metric you headline is a product decision.**
For Marble, dollars. For a research paper, maybe F1. Know which room you're in.

An LLM judge is used only where determinism can't reach (summary quality in
the handoff suite), and even then we validate the judge against your own
human labels and report its agreement rate. Deterministic metrics carry
the leaderboard.

## 7. Reliability: pass^k

Run the same case k times. A model that succeeds 80% of single runs succeeds
only ~41% of the time on all 4 runs (0.8^4). tau-bench showed average success
hides inconsistency. For an agent paying invoices every day, consistency is
the product. Week 2 adds k=4.

## 8. What to do next

1. Run `python3 run_demo.py`, then open `suites/reconcile.jsonl` and read
   three cases by hand. Check the planted truth yourself.
2. Answer the 5 check questions in README.md, out loud or in chat.
3. Then we wire one real model adapter and run the first paid table
   (your approval first, a few dollars, text only).

Papers: tau-bench https://arxiv.org/abs/2406.12045 ·
AgentBench https://arxiv.org/abs/2308.03688
