"""关系分类评测：按类精确率 / 召回率 / F值。"""

from __future__ import annotations

from collections import defaultdict


def _prf(tp: int, pred_n: int, gold_n: int) -> dict[str, float]:
    precision = tp / pred_n if pred_n else 0.0
    recall = tp / gold_n if gold_n else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support": gold_n,
    }


def evaluate_relations(
    y_true: list[str],
    y_pred: list[str],
    relation_types: list[str],
) -> dict:
    gold: dict[str, int] = defaultdict(int)
    pred: dict[str, int] = defaultdict(int)
    tp: dict[str, int] = defaultdict(int)
    for t, p in zip(y_true, y_pred):
        gold[t] += 1
        pred[p] += 1
        if t == p:
            tp[t] += 1

    by_type = {}
    for rel in relation_types:
        by_type[rel] = _prf(tp[rel], pred[rel], gold[rel])

    acc = (sum(tp.values()) / len(y_true)) if y_true else 0.0
    overall = _prf(sum(tp.values()), len(y_pred), len(y_true))
    overall["accuracy"] = round(acc, 4)
    return {"overall": overall, "by_type": by_type}
