import json
from collections import Counter
from pathlib import Path
from typing import Any


def _normalize_label(text: str) -> str:
    return " ".join(text.strip().split()).lower()


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def compute_and_save_classification_metrics(prediction_file: str | Path, output_file: str | Path) -> dict[str, Any]:
    prediction_path = Path(prediction_file)
    output_path = Path(output_file)
    rows: list[dict[str, str]] = []

    with prediction_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "predict" not in obj or "label" not in obj:
                continue
            rows.append(
                {
                    "predict": _normalize_label(str(obj["predict"])),
                    "label": _normalize_label(str(obj["label"])),
                }
            )

    if not rows:
        raise ValueError(f"No valid prediction rows found in {prediction_path}.")

    labels = sorted({r["label"] for r in rows} | {r["predict"] for r in rows})
    confusion: dict[str, Counter[str]] = {label: Counter() for label in labels}

    correct = 0
    for row in rows:
        truth = row["label"]
        pred = row["predict"]
        confusion[truth][pred] += 1
        if truth == pred:
            correct += 1

    total = len(rows)
    accuracy = _safe_div(correct, total)

    per_class = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][other] for other in labels if other != label)
        support = sum(confusion[label].values())

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)

        per_class.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    macro_precision = _safe_div(sum(item["precision"] for item in per_class), len(per_class))
    macro_recall = _safe_div(sum(item["recall"] for item in per_class), len(per_class))
    macro_f1 = _safe_div(sum(item["f1"] for item in per_class), len(per_class))

    confusion_dict = {
        truth: {pred: int(confusion[truth][pred]) for pred in labels}
        for truth in labels
    }

    metrics = {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "labels": labels,
        "per_class": per_class,
        "confusion": confusion_dict,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics
