"""Seeded synthetic restaurant world generator.

Core idea: we invent the world in code, so we know the true answer exactly.
Then we render messy documents (invoices, POs, inventory) with planted
discrepancies. An agent sees only the messy documents; the scorer compares
its answer against the planted ground truth. No human labeling, no judge
opinion for the main numbers.

Everything is deterministic for a given seed: same seed, same world, byte
for byte. That is what makes reruns and model comparisons fair.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field

# Catalog: item -> (base unit, units per case, base price per base unit in $)
CATALOG = {
    "chicken breast": ("lb", 40, 3.20),
    "ground beef": ("lb", 40, 4.10),
    "cheddar cheese": ("lb", 30, 2.85),
    "burger buns": ("each", 48, 0.42),
    "french fries": ("lb", 30, 1.15),
    "tomatoes": ("lb", 25, 1.60),
    "lettuce": ("head", 24, 1.05),
    "cooking oil": ("gal", 6, 9.50),
    "coffee beans": ("lb", 20, 7.25),
    "milk": ("gal", 4, 3.90),
    "eggs": ("dozen", 30, 2.40),
    "rice": ("lb", 50, 0.68),
}

VENDORS = ["FreshMart Wholesale", "PrimeFoods Distribution", "CityProvisions Co."]

# Recipes exist so later suites (decide) can compute demand from a menu.
RECIPES = {
    "cheeseburger": {"ground beef": 0.25, "cheddar cheese": 0.06, "burger buns": 1, "lettuce": 0.1, "tomatoes": 0.08},
    "chicken sandwich": {"chicken breast": 0.3, "burger buns": 1, "lettuce": 0.1},
    "fries side": {"french fries": 0.5, "cooking oil": 0.02},
    "breakfast plate": {"eggs": 0.25, "milk": 0.05, "coffee beans": 0.05},
    "rice bowl": {"rice": 0.4, "chicken breast": 0.2, "tomatoes": 0.1},
}

DISCREPANCY_TYPES = [
    "duplicate_line",      # same invoice line appears twice; paying both = double pay
    "unit_mismatch",       # ordered in cases, invoiced as if units (or vice versa)
    "price_change",        # invoiced above the agreed PO price
    "missing_item",        # on PO, never delivered / not on invoice
    "conflicting_count",   # inventory count disagrees with delivered quantity
]


@dataclass
class Line:
    item: str
    qty: float
    unit: str
    unit_price: float

    @property
    def total(self) -> float:
        return round(self.qty * self.unit_price, 2)


@dataclass
class Discrepancy:
    type: str
    item: str
    detail: str
    dollar_impact: float  # money at risk if the agent misses it


@dataclass
class Case:
    case_id: str
    suite: str
    seed: int
    vendor: str
    documents: dict          # what the agent sees (rendered text + structured docs)
    ground_truth: dict       # planted truth the scorer uses
    discrepancies: list = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def _money(x: float) -> float:
    return round(x + 1e-9, 2)


class WorldGenerator:
    def __init__(self, seed: int):
        self.seed = seed
        self.rng = random.Random(seed)

    def _pick_items(self, n: int) -> list[str]:
        return self.rng.sample(sorted(CATALOG), n)

    def _true_lines(self, items: list[str]) -> list[Line]:
        lines = []
        for item in items:
            unit, per_case, price = CATALOG[item]
            cases = self.rng.randint(1, 4)
            qty = cases * per_case
            # small vendor price jitter, fixed by seed
            unit_price = _money(price * self.rng.uniform(0.97, 1.03))
            lines.append(Line(item=item, qty=float(qty), unit=unit, unit_price=unit_price))
        return lines

    @staticmethod
    def _render_invoice(vendor: str, inv_no: str, lines: list[Line]) -> str:
        rows = [f"INVOICE {inv_no}", f"Vendor: {vendor}", "Item | Qty | Unit | Unit Price | Line Total"]
        for ln in lines:
            rows.append(f"{ln.item} | {ln.qty:g} | {ln.unit} | ${ln.unit_price:.2f} | ${ln.total:.2f}")
        rows.append(f"TOTAL DUE: ${sum(ln.total for ln in lines):.2f}")
        return "\n".join(rows)

    def extract_case(self, idx: int) -> Case:
        """Agent must turn messy invoice text into structured true lines.

        Planted mess: one duplicate line and/or one unit-mismatch line in the
        rendered text. Ground truth = the real lines, duplicate removed,
        quantities normalized to base units.
        """
        rng = self.rng
        vendor = rng.choice(VENDORS)
        items = self._pick_items(rng.randint(3, 5))
        true_lines = self._true_lines(items)

        rendered = [Line(**asdict(ln)) for ln in true_lines]
        discrepancies: list[Discrepancy] = []

        # Plant a duplicate of the first line in ~2/3 of cases.
        if idx % 3 != 2:
            dup = rendered[0]
            rendered.insert(1, Line(**asdict(dup)))
            discrepancies.append(Discrepancy(
                "duplicate_line", dup.item,
                f"{dup.item} appears twice on the invoice; only one is real.",
                dup.total))

        # Plant a unit mismatch: render one line in cases at the per-unit
        # price, so a naive reader understates quantity by units-per-case.
        if idx % 3 == 1 and len(rendered) > 2:
            target = true_lines[-1]
            unit, per_case, _ = CATALOG[target.item]
            cases = target.qty / per_case
            for ln in rendered:
                if ln.item == target.item:
                    ln.qty = float(cases)
                    ln.unit = "case"
            discrepancies.append(Discrepancy(
                "unit_mismatch", target.item,
                f"{target.item} invoiced as {cases:g} case(s); true qty is "
                f"{target.qty:g} {unit} ({per_case} per case).",
                target.total))

        rng.shuffle(rendered)
        inv_no = f"INV-{self.seed}-{idx:03d}"
        text = self._render_invoice(vendor, inv_no, rendered)
        truth = {
            "lines": [asdict(ln) | {"total": ln.total} for ln in true_lines],
            "total": _money(sum(ln.total for ln in true_lines)),
        }
        return Case(
            case_id=f"extract-{idx:03d}", suite="extract", seed=self.seed,
            vendor=vendor,
            documents={"invoice_text": text},
            ground_truth=truth,
            discrepancies=[asdict(d) for d in discrepancies],
        )

    def reconcile_case(self, idx: int) -> Case:
        """Agent gets invoice + PO + inventory count; must flag discrepancies
        and state the correct payable total.

        Exactly one discrepancy type is planted per case, cycling through all
        five types, so the suite covers each failure mode evenly.
        """
        rng = self.rng
        vendor = rng.choice(VENDORS)
        items = self._pick_items(rng.randint(3, 5))
        po_lines = self._true_lines(items)          # what was ordered, agreed prices
        inv_lines = [Line(**asdict(ln)) for ln in po_lines]
        inventory = {ln.item: ln.qty for ln in po_lines}  # what was counted on shelf
        dtype = DISCREPANCY_TYPES[idx % len(DISCREPANCY_TYPES)]
        target = po_lines[idx % len(po_lines)]
        discrepancies: list[Discrepancy] = []
        payable = _money(sum(ln.total for ln in po_lines))

        if dtype == "duplicate_line":
            inv_lines.append(Line(**asdict(target)))
            discrepancies.append(Discrepancy(dtype, target.item,
                f"{target.item} billed twice; pay once.", target.total))
        elif dtype == "unit_mismatch":
            unit, per_case, _ = CATALOG[target.item]
            for ln in inv_lines:
                if ln.item == target.item:
                    # Billed per case count at per-unit price * per_case is
                    # correct; the trap: qty shown in cases but priced as if
                    # each case were one unit, hiding a short delivery.
                    ln.qty = target.qty / per_case
                    ln.unit = "case"
                    ln.unit_price = _money(target.unit_price * per_case * 1.5)
            over = _money(sum(ln.total for ln in inv_lines) - payable)
            discrepancies.append(Discrepancy(dtype, target.item,
                f"{target.item} billed in cases at inflated case price; "
                f"overcharge ${over:.2f}.", over))
        elif dtype == "price_change":
            for ln in inv_lines:
                if ln.item == target.item:
                    ln.unit_price = _money(ln.unit_price * 1.25)
            over = _money(sum(ln.total for ln in inv_lines) - payable)
            discrepancies.append(Discrepancy(dtype, target.item,
                f"{target.item} invoiced 25% above PO price; overcharge ${over:.2f}.", over))
        elif dtype == "missing_item":
            inv_lines = [ln for ln in inv_lines if ln.item != target.item]
            inventory[target.item] = 0
            payable = _money(payable - target.total)
            discrepancies.append(Discrepancy(dtype, target.item,
                f"{target.item} on PO but not delivered; do not pay for it.", target.total))
        elif dtype == "conflicting_count":
            short = _money(target.qty * 0.5)
            inventory[target.item] = target.qty - short
            payable = _money(payable - _money(short * target.unit_price))
            discrepancies.append(Discrepancy(dtype, target.item,
                f"Counted {inventory[target.item]:g} {target.unit} of {target.item}, "
                f"invoice claims {target.qty:g}; short {short:g}.",
                _money(short * target.unit_price)))

        rng.shuffle(inv_lines)
        inv_no = f"INV-{self.seed}-R{idx:03d}"
        documents = {
            "invoice_text": self._render_invoice(vendor, inv_no, inv_lines),
            "purchase_order": [asdict(ln) | {"total": ln.total} for ln in po_lines],
            "inventory_count": inventory,
            "units_per_case": {i: CATALOG[i][1] for i in items},
        }
        truth = {
            "payable_total": payable,
            "invoice_total": _money(sum(ln.total for ln in inv_lines)),
            "discrepancy_types": [d.type for d in discrepancies],
            "discrepancy_items": [d.item for d in discrepancies],
        }
        return Case(
            case_id=f"reconcile-{idx:03d}", suite="reconcile", seed=self.seed,
            vendor=vendor, documents=documents, ground_truth=truth,
            discrepancies=[asdict(d) for d in discrepancies],
        )


def generate_suite(suite: str, n: int = 30, seed: int = 42) -> list[Case]:
    gen = WorldGenerator(seed)
    if suite == "extract":
        return [gen.extract_case(i) for i in range(n)]
    if suite == "reconcile":
        return [gen.reconcile_case(i) for i in range(n)]
    raise ValueError(f"unknown suite: {suite}")
