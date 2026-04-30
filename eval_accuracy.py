import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_PREDICTION_FILE = Path(
    r"E:\fl\lora\LlamaFactory\saves\Qwen2-1.5B-Instruct\lora\controlA_feature_train0_adapt1_eval2\generated_predictions.jsonl"
)

LABEL_ABBR = {
    "inner race fault": "IR",
    "normal": "N",
    "outer race fault": "OR",
    "ball fault": "B",
}


def normalize_label(text: str) -> str:
    return " ".join(text.strip().split()).lower()


def to_abbr(label: str) -> str:
    if label in LABEL_ABBR:
        return LABEL_ABBR[label]

    parts = [token for token in label.replace("_", " ").split() if token]
    if not parts:
        return label
    if len(parts) == 1:
        return parts[0][:3].upper()
    return "".join(word[0].upper() for word in parts)


def display_label(label: str, use_abbr: bool = True) -> str:
    return to_abbr(label) if use_abbr else label.title()


def load_predictions(file_path: Path) -> list[dict]:
    records = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            if "predict" not in row or "label" not in row:
                raise ValueError(f"Line {line_no} is missing `predict` or `label`.")

            records.append(
                {
                    "line_no": line_no,
                    "predict_raw": row["predict"],
                    "label_raw": row["label"],
                    "predict": normalize_label(str(row["predict"])),
                    "label": normalize_label(str(row["label"])),
                }
            )

    if not records:
        raise ValueError("No valid prediction records found.")

    return records


def compute_metrics(records: list[dict]) -> dict:
    labels = sorted({record["label"] for record in records} | {record["predict"] for record in records})
    confusion = {label: Counter() for label in labels}
    mismatches = []

    correct = 0
    for record in records:
        truth = record["label"]
        pred = record["predict"]
        confusion[truth][pred] += 1
        if truth == pred:
            correct += 1
        else:
            mismatches.append(record)

    total = len(records)
    accuracy = correct / total

    per_class = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][other] for other in labels if other != label)
        support = sum(confusion[label].values())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        per_class.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        )

    macro_precision = sum(item["precision"] for item in per_class) / len(per_class)
    macro_recall = sum(item["recall"] for item in per_class) / len(per_class)
    macro_f1 = sum(item["f1"] for item in per_class) / len(per_class)

    label_distribution = Counter(record["label"] for record in records)
    pred_distribution = Counter(record["predict"] for record in records)

    return {
        "labels": labels,
        "confusion": confusion,
        "mismatches": mismatches,
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "per_class": per_class,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "label_distribution": label_distribution,
        "pred_distribution": pred_distribution,
    }


def format_ratio(value: float) -> str:
    return f"{value:.2%}"


def build_confusion_array(metrics: dict) -> np.ndarray:
    return np.array(
        [[metrics["confusion"][truth][pred] for pred in metrics["labels"]] for truth in metrics["labels"]],
        dtype=int,
    )


def plot_confusion_matrix(metrics: dict, output_path: Path, normalize: bool, use_abbr: bool = True) -> None:
    matrix = build_confusion_array(metrics)
    display_matrix = matrix.astype(float)
    fmt = "d"
    colorbar_label = "Count"
    title_suffix = "Counts"

    if normalize:
        row_sums = display_matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        display_matrix = display_matrix / row_sums
        fmt = ".2f"
        colorbar_label = "Row-wise ratio"
        title_suffix = "Normalized"

    labels = [display_label(label, use_abbr=use_abbr) for label in metrics["labels"]]

    fig, ax = plt.subplots(figsize=(10, 8), dpi=200)
    image = ax.imshow(display_matrix, cmap="Blues")
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(colorbar_label)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=0, ha="center")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(
        f"Confusion Matrix ({title_suffix})  Accuracy={metrics['accuracy']:.2%}, Macro-F1={metrics['macro_f1']:.4f}"
    )

    threshold = display_matrix.max() / 2 if display_matrix.size else 0
    for i in range(display_matrix.shape[0]):
        for j in range(display_matrix.shape[1]):
            value = display_matrix[i, j]
            text = f"{int(value)}" if fmt == "d" else format(value, fmt)
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=10,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def print_summary(metrics: dict, show_errors: int, use_abbr: bool = True) -> None:
    print(f"File accuracy: {format_ratio(metrics['accuracy'])} ({metrics['correct']}/{metrics['total']})")
    print()

    print("Per-class metrics:")
    print(f"{'label':20} {'precision':>10} {'recall':>10} {'f1':>10} {'support':>10}")
    for item in metrics["per_class"]:
        label = display_label(item["label"], use_abbr=use_abbr)
        print(
            f"{label[:20]:20} "
            f"{item['precision']:10.4f} "
            f"{item['recall']:10.4f} "
            f"{item['f1']:10.4f} "
            f"{item['support']:10d}"
        )

    print()
    print(
        "Macro average: "
        f"precision={metrics['macro_precision']:.4f}, "
        f"recall={metrics['macro_recall']:.4f}, "
        f"f1={metrics['macro_f1']:.4f}"
    )
    print()

    print("Label distribution:")
    for label in metrics["labels"]:
        print(f"  {display_label(label, use_abbr=use_abbr)}: {metrics['label_distribution'][label]}")

    print()
    print("Prediction distribution:")
    for label in metrics["labels"]:
        print(f"  {display_label(label, use_abbr=use_abbr)}: {metrics['pred_distribution'][label]}")

    print()
    print("Confusion matrix (rows=true, cols=pred):")
    header = ["true\\pred"] + [display_label(label, use_abbr=use_abbr) for label in metrics["labels"]]
    widths = [20] + [20 for _ in metrics["labels"]]
    print("".join(text.ljust(width) for text, width in zip(header, widths)))
    for truth in metrics["labels"]:
        row = [display_label(truth, use_abbr=use_abbr)] + [str(metrics["confusion"][truth][pred]) for pred in metrics["labels"]]
        print("".join(text.ljust(width) for text, width in zip(row, widths)))

    if show_errors > 0:
        print()
        print(f"First {min(show_errors, len(metrics['mismatches']))} mismatches:")
        for item in metrics["mismatches"][:show_errors]:
            print(
                f"  line {item['line_no']}: "
                f"label={item['label_raw'].strip()!r}, predict={item['predict_raw'].strip()!r}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classification accuracy from LlamaFactory generated_predictions.jsonl.")
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_PREDICTION_FILE,
        help="Path to generated_predictions.jsonl",
    )
    parser.add_argument(
        "--show-errors",
        type=int,
        default=10,
        help="How many wrong predictions to print.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable plotting confusion matrix heatmaps.",
    )
    parser.add_argument(
        "--full-label",
        action="store_true",
        help="Use full label names instead of abbreviations.",
    )
    args = parser.parse_args()

    records = load_predictions(args.file)
    metrics = compute_metrics(records)
    use_abbr = not args.full_label
    print_summary(metrics, max(args.show_errors, 0), use_abbr=use_abbr)

    if not args.no_plot:
        count_plot_file = args.file.with_name("confusion_matrix.png")
        ratio_plot_file = args.file.with_name("confusion_matrix_normalized.png")

        plot_confusion_matrix(metrics, count_plot_file, normalize=False, use_abbr=use_abbr)
        plot_confusion_matrix(metrics, ratio_plot_file, normalize=True, use_abbr=use_abbr)

        print()
        print(f"Saved confusion matrix heatmap to: {count_plot_file}")
        print(f"Saved normalized confusion matrix heatmap to: {ratio_plot_file}")


if __name__ == "__main__":
    main()
