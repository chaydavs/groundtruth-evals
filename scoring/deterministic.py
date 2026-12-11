"""Deterministic scorers: no judge, no opinion. Compare against planted truth.

Extract score: precision / recall / F1 over lines, field accuracy on matched
lines, and dollar error on the total.
Reconcile score: dollar error on payable total, discrepancy precision/recall,
and duplicate-payment detection (did the agent catch a double bill?).
"""
from __future__ import annotations


def _norm(item: str) -> str:
    return item.strip().lower()


def score_extract(predicted_lines: list[dict], truth: dict) -> dict:
    """predicted_lines: [{item, qty, unit, unit_price}, ...]"""
    truth_by_item = {_norm(ln["item"]): ln for ln in truth["lines"]}
    pred_by_item: dict[str, list[dict]] = {}
    for ln in predicted_lines:
        pred_by_item.setdefault(_norm(ln["item"]), []).append(ln)

    matched = 0
    field_checks = 0
    field_correct = 0
    for item, t in truth_by_item.items():
        preds = pred_by_item.get(item, [])
        if not preds:
            continue
        matched += 1
        p = preds[0]
        for field_name in ("qty", "unit", "unit_price"):
            field_checks += 1
            pv, tv = p.get(field_name), t[field_name]
            ok = (abs(float(pv) - float(tv)) < 0.011) if isinstance(tv, (int, float)) \
                else (_norm(str(pv)) == _norm(str(tv)))
            field_correct += int(ok)

    n_pred = len(predicted_lines)
    n_truth = len(truth["lines"])
    precision = matched / n_pred if n_pred else 0.0
    recall = matched / n_truth if n_truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    pred_total = round(sum(float(ln["qty"]) * float(ln["unit_price"]) for ln in predicted_lines), 2)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "field_accuracy": round(field_correct / field_checks, 4) if field_checks else 0.0,
        "predicted_total": pred_total,
        "true_total": truth["total"],
        "dollar_error": round(abs(pred_total - truth["total"]), 2),
        "exact": bool(f1 == 1.0 and abs(pred_total - truth["total"]) < 0.011
                      and field_checks == field_correct),
    }


def score_reconcile(prediction: dict, truth: dict) -> dict:
    """prediction: {payable_total: float, flagged: [{type, item}, ...]}"""
    pred_flags = {(_norm(f["type"]), _norm(f["item"])) for f in prediction.get("flagged", [])}
    true_flags = {(_norm(t), _norm(i)) for t, i in
                  zip(truth["discrepancy_types"], truth["discrepancy_items"])}
    hits = len(pred_flags & true_flags)
    precision = hits / len(pred_flags) if pred_flags else (1.0 if not true_flags else 0.0)
    recall = hits / len(true_flags) if true_flags else 1.0
    dollar_error = round(abs(float(prediction["payable_total"]) - truth["payable_total"]), 2)
    duplicate_truth = any(t == "duplicate_line" for t, _ in true_flags)
    duplicate_caught = any(t == "duplicate_line" for t, _ in pred_flags) if duplicate_truth else None
    return {
        "dollar_error": dollar_error,
        "flag_precision": round(precision, 4),
        "flag_recall": round(recall, 4),
        "duplicate_payment_detected": duplicate_caught,
        "exact": bool(dollar_error < 0.011 and recall == 1.0 and precision == 1.0),
    }


def summarize(scores: list[dict]) -> dict:
    if not scores:
        return {}
    n = len(scores)
    out = {"cases": n, "exact_rate": round(sum(s["exact"] for s in scores) / n, 4),
           "mean_dollar_error": round(sum(s["dollar_error"] for s in scores) / n, 2),
           "max_dollar_error": max(s["dollar_error"] for s in scores)}
    for key in ("f1", "field_accuracy", "flag_recall"):
        if key in scores[0]:
            out[f"mean_{key}"] = round(sum(s[key] for s in scores) / n, 4)
    dups = [s["duplicate_payment_detected"] for s in scores
            if s.get("duplicate_payment_detected") is not None]
    if dups:
        out["duplicate_detection_rate"] = round(sum(dups) / len(dups), 4)
    return out
