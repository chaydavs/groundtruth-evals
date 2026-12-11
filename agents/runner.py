"""Model runner interface.

One interface, many backends. The MockModel is a naive rule-based agent used
for tests and demos: it parses invoice text literally and pays the invoice
total, so it falls for duplicates and unit traps exactly like a careless
agent would. That gives the scorer something real to catch, for free.

Real adapters are stubbed: they read API keys from environment variables and
refuse to run without Sai's explicit approval for paid calls. No keys are
hardcoded, and nothing in this repo spends money by default.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request


class Model:
    name = "base"

    def extract(self, case) -> list[dict]:
        raise NotImplementedError

    def reconcile(self, case) -> dict:
        raise NotImplementedError


_LINE_RE = re.compile(r"^(.+?) \| ([\d.]+) \| (\S+) \| \$([\d.]+) \| \$([\d.]+)$", re.M)


def parse_invoice_text(text: str) -> list[dict]:
    return [
        {"item": m.group(1).strip(), "qty": float(m.group(2)), "unit": m.group(3),
         "unit_price": float(m.group(4))}
        for m in _LINE_RE.finditer(text)
    ]


class MockModel(Model):
    """Naive agent: trusts the invoice completely. Baseline to beat."""
    name = "mock-naive"

    def extract(self, case) -> list[dict]:
        return parse_invoice_text(case.documents["invoice_text"])

    def reconcile(self, case) -> dict:
        lines = parse_invoice_text(case.documents["invoice_text"])
        total = round(sum(ln["qty"] * ln["unit_price"] for ln in lines), 2)
        return {"payable_total": total, "flagged": []}


class CarefulMockModel(Model):
    """Slightly careful agent: dedupes identical lines, flags duplicates.
    Still falls for unit/price/count traps. Shows partial credit working."""
    name = "mock-careful"

    def extract(self, case) -> list[dict]:
        seen, out = set(), []
        for ln in parse_invoice_text(case.documents["invoice_text"]):
            key = (ln["item"], ln["qty"], ln["unit"], ln["unit_price"])
            if key not in seen:
                seen.add(key)
                out.append(ln)
        return out

    def reconcile(self, case) -> dict:
        lines = parse_invoice_text(case.documents["invoice_text"])
        seen, flagged, total = set(), [], 0.0
        for ln in lines:
            key = (ln["item"], ln["qty"], ln["unit"], ln["unit_price"])
            if key in seen:
                flagged.append({"type": "duplicate_line", "item": ln["item"]})
                continue
            seen.add(key)
            total += ln["qty"] * ln["unit_price"]
        return {"payable_total": round(total, 2), "flagged": flagged}


class _StubAdapter(Model):
    env_key = ""
    provider = ""

    def __init__(self, model_id: str, approved_paid_calls: bool = False):
        self.model_id = model_id
        self.name = f"{self.provider}:{model_id}"
        self.approved = approved_paid_calls

    def _guard(self):
        if not os.environ.get(self.env_key):
            raise RuntimeError(f"{self.env_key} not set; refusing to run {self.name}")
        if not self.approved:
            raise RuntimeError(
                "Paid API calls need Sai's explicit approval first. "
                "Pass approved_paid_calls=True only after he says go.")
        raise NotImplementedError(
            f"{self.name} adapter is a stub. Implement the API call here "
            "(same prompts, temperature fixed, log tokens/latency/cost).")

    def extract(self, case):
        self._guard()

    def reconcile(self, case):
        self._guard()


class AnthropicModel(_StubAdapter):
    env_key = "ANTHROPIC_API_KEY"
    provider = "anthropic"


class OpenAIModel(_StubAdapter):
    env_key = "OPENAI_API_KEY"
    provider = "openai"


class GeminiModel(_StubAdapter):
    env_key = "GEMINI_API_KEY"
    provider = "gemini"


def parse_json_loose(text):
    """Robust JSON extraction from model output. Returns parsed object or None.
    Handles code fences, prose around JSON, trailing commas."""
    if text is None:
        return None
    if isinstance(text, (dict, list)):
        return text
    t = str(text).strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    for cand in (t,):
        try:
            return json.loads(cand)
        except Exception:
            pass
    # find first balanced {...} or [...]
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        i = t.find(start_ch)
        while i != -1:
            depth, in_str, esc = 0, False, False
            for j in range(i, len(t)):
                c = t[j]
                if in_str:
                    if esc: esc = False
                    elif c == "\\": esc = True
                    elif c == '"': in_str = False
                elif c == '"': in_str = True
                elif c == start_ch: depth += 1
                elif c == end_ch:
                    depth -= 1
                    if depth == 0:
                        frag = re.sub(r",\s*([}\]])", r"\1", t[i:j+1])
                        try:
                            return json.loads(frag)
                        except Exception:
                            break
            i = t.find(start_ch, i + 1)
    return None


def _num(x, default=0.0):
    try:
        return float(str(x).replace("$", "").replace(",", ""))
    except Exception:
        return default


class OllamaModel(Model):
    """Local open-weight model via Ollama (default) or any OpenAI-compatible
    local server such as llama.cpp's llama-server (api_style="openai").
    Free, temperature 0, JSON-only prompts, failures counted not hidden."""
    def __init__(self, model_id="qwen2.5:1.5b", base_url="http://127.0.0.1:11434",
                 api_style="ollama", timeout=300):
        self.model_id = model_id
        self.name = f"local:{model_id}"
        self.base_url = base_url.rstrip("/")
        self.api_style = api_style
        self.timeout = timeout
        self.stats = {"calls": 0, "parse_failures": 0, "http_failures": 0,
                      "latencies_s": [], "failure_examples": []}

    def _chat(self, prompt):
        self.stats["calls"] += 1
        t0 = time.time()
        try:
            if self.api_style == "openai":
                url = self.base_url + "/v1/chat/completions"
                body = {"model": self.model_id, "temperature": 0,
                        "messages": [{"role": "user", "content": prompt}],
                        "response_format": {"type": "json_object"}}
            else:
                url = self.base_url + "/api/chat"
                body = {"model": self.model_id, "stream": False, "format": "json",
                        "options": {"temperature": 0, "num_ctx": 2048},
                        "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode())
            if self.api_style == "openai":
                text = data["choices"][0]["message"]["content"]
            else:
                text = data["message"]["content"]
        except Exception as e:
            self.stats["http_failures"] += 1
            self.stats["failure_examples"].append(f"HTTP: {e}")
            text = ""
        dt = time.time() - t0
        self.stats["latencies_s"].append(round(dt, 3))
        parsed = parse_json_loose(text)
        if parsed is None:
            self.stats["parse_failures"] += 1
            if len(self.stats["failure_examples"]) < 5:
                self.stats["failure_examples"].append(str(text)[:300])
        return parsed

    def extract(self, case):
        prompt = (
            "Extract the invoice lines. Remove exact duplicate lines (same item, qty, unit, price) keeping one. "
            "Reply with ONLY JSON: {\"lines\":[{\"item\":str,\"qty\":number,\"unit\":str,\"unit_price\":number}]}\n\n"
            + case.documents["invoice_text"])
        parsed = self._chat(prompt)
        lines = parsed.get("lines", []) if isinstance(parsed, dict) else (parsed or [])
        out = []
        for ln in lines if isinstance(lines, list) else []:
            if isinstance(ln, dict) and ln.get("item"):
                out.append({"item": str(ln["item"]), "qty": _num(ln.get("qty")),
                            "unit": str(ln.get("unit", "")), "unit_price": _num(ln.get("unit_price"))})
        return out

    def reconcile(self, case):
        docs = case.documents
        prompt = (
            "You reconcile a restaurant invoice against the purchase order (PO) and inventory count. "
            "Find discrepancies of types: duplicate_line, unit_mismatch, price_change, missing_item, conflicting_count. "
            "payable_total is what should actually be paid after correcting discrepancies (use PO prices/quantities for ordered goods received). "
            "Reply with ONLY JSON: {\"payable_total\":number,\"flagged\":[{\"type\":str,\"item\":str}]}\n\n"
            f"INVOICE:\n{docs['invoice_text']}\n\nPURCHASE ORDER:\n{json.dumps(docs.get('purchase_order'))}\n\n"
            f"INVENTORY COUNT:\n{json.dumps(docs.get('inventory_count'))}\n\nUNITS PER CASE:\n{json.dumps(docs.get('units_per_case'))}")
        parsed = self._chat(prompt)
        if not isinstance(parsed, dict):
            return {"payable_total": 0.0, "flagged": []}
        flagged = [{"type": str(f.get("type", "")), "item": str(f.get("item", ""))}
                   for f in parsed.get("flagged", []) if isinstance(f, dict)]
        return {"payable_total": _num(parsed.get("payable_total")), "flagged": flagged}


def run_suite(model: Model, cases) -> list[dict]:
    from scoring.deterministic import score_extract, score_reconcile
    scores = []
    for case in cases:
        if case.suite == "extract":
            scores.append(score_extract(model.extract(case), case.ground_truth))
        elif case.suite == "reconcile":
            scores.append(score_reconcile(model.reconcile(case), case.ground_truth))
        else:
            raise ValueError(case.suite)
    return scores
