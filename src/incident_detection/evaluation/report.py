"""Markdown tables for docs/RESULTS.md, built from the saved evaluation files.

Every number in the results document comes from a metrics file written by an
evaluation run, a training run's results.csv or a latency file, never typed in by hand.

Example:
    python -m incident_detection.evaluation.report zero_shot_yolo26n ft_yolo26n ft_yolo26s \\
        --runs ft_yolo26n ft_yolo26s --latency latency.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from incident_detection.config import data_root
from incident_detection.data.detrac import CLASS_NAMES

CONDITIONS = ["sunny", "cloudy", "rainy", "night"]
SHARED_CLASSES = ["car", "bus", "truck"]


def load(name: str, split: str) -> dict:
    path = data_root() / "eval" / name / f"metrics_{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))["metrics"]


def ultralytics_val(name: str, split: str) -> float | None:
    path = data_root() / "eval" / name / f"ultralytics_val_{split}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["map50_95"]


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def overall_table(names: list[str], split: str) -> str:
    lines = [
        "| model | mAP50 | mAP50-95 | precision | recall | class-agnostic mAP50-95 "
        "| Ultralytics val mAP50-95 (multi-label) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in names:
        m = load(name, split)
        a = m["all"]
        lines.append(
            f"| {name} | {fmt(a['map50'])} | {fmt(a['map50_95'])} | {fmt(a['precision'])} | "
            f"{fmt(a['recall'])} | {fmt(m['all_class_agnostic']['map50_95'])} | "
            f"{fmt(ultralytics_val(name, split))} |"
        )
    return "\n".join(lines)


def shared_class_table(names: list[str], split: str) -> str:
    """Car, bus and truck only, two ways: the plain mean of the three per-class APs from
    the four-class evaluation, and the evaluation with vans as don't-care."""
    lines = [
        "| model | mAP50-95, 4 classes | mean AP50-95 car/bus/truck | "
        "car/bus/truck, vans ignored: mAP50 | mAP50-95 |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        m = load(name, split)
        per_class = m["all"]["per_class"]
        plain = sum(per_class[c]["ap50_95"] for c in SHARED_CLASSES) / len(SHARED_CLASSES)
        shared = m.get("car_bus_truck")
        lines.append(
            f"| {name} | {fmt(m['all']['map50_95'])} | {fmt(plain)} | "
            f"{fmt(shared['map50'] if shared else None)} | "
            f"{fmt(shared['map50_95'] if shared else None)} |"
        )
    return "\n".join(lines)


def per_class_table(names: list[str], split: str) -> str:
    header = "| model | " + " | ".join(f"{c} AP50 | {c} AP50-95" for c in CLASS_NAMES) + " |"
    lines = [header, "|---|" + "---|" * (2 * len(CLASS_NAMES))]
    for name in names:
        per_class = load(name, split)["all"]["per_class"]
        cells = []
        for c in CLASS_NAMES:
            cm = per_class.get(c)
            cells += [fmt(cm["ap50"] if cm else None), fmt(cm["ap50_95"] if cm else None)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    counts = load(names[0], split)["all"]["per_class"]
    lines.append(
        "| test boxes | "
        + " | ".join(f"{counts[c]['n_gt'] if c in counts else 0} | " for c in CLASS_NAMES)
        + "|"
    )
    return "\n".join(lines)


def condition_table(names: list[str], split: str, suffix: str = "") -> str:
    lines = [
        "| model | " + " | ".join(CONDITIONS) + " |",
        "|---|" + "---|" * len(CONDITIONS),
    ]
    for name in names:
        m = load(name, split)
        cells = [fmt(m[c + suffix]["map50_95"]) if c + suffix in m else "n/a" for c in CONDITIONS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def training_table(runs: list[str]) -> str:
    lines = [
        "| run | epochs run | best epoch | val mAP50 | val mAP50-95 | training time (h) | GPU |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        run_dir = data_root() / "runs" / "detect" / run
        with (run_dir / "results.csv").open(encoding="utf-8") as handle:
            rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(handle)]
        # Ultralytics keeps best.pt by fitness, which in this release is mAP50-95.
        best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
        summary_path = run_dir / "train_summary.json"
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        )
        hours = summary.get("train_seconds")
        lines.append(
            f"| {run} | {len(rows)} | {int(float(best['epoch']))} | "
            f"{float(best['metrics/mAP50(B)']):.3f} | {float(best['metrics/mAP50-95(B)']):.3f} | "
            f"{fmt(hours / 3600 if hours else None)} | {summary.get('gpu', 'n/a')} |"
        )
    return "\n".join(lines)


def latency_table(path: Path) -> str:
    lines = [
        "| weights | device | threads | full predict mean (ms) | p95 (ms) | "
        "model only mean (ms) | frames per second |",
        "|---|---|---|---|---|---|---|",
    ]
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        lines.append(
            f"| {Path(r['weights']).parent.parent.name or r['weights']} | {r['device']} | "
            f"{r['torch_threads']} | {r['total_ms_mean']:.1f} | {r['total_ms_p95']:.1f} | "
            f"{r['inference_ms_mean']:.1f} | {r['fps_total']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print results tables as Markdown.")
    parser.add_argument("names", nargs="+", help="evaluation folders under eval/")
    parser.add_argument("--split", default="test")
    parser.add_argument("--runs", nargs="*", default=[], help="training runs under runs/detect")
    parser.add_argument("--latency", type=Path, help="latency JSON lines file")
    args = parser.parse_args()
    print(f"#### Overall ({args.split} split)\n\n{overall_table(args.names, args.split)}\n")
    print(f"#### Car, bus and truck only\n\n{shared_class_table(args.names, args.split)}\n")
    print(f"#### Per class\n\n{per_class_table(args.names, args.split)}\n")
    print(f"#### mAP50-95 per condition\n\n{condition_table(args.names, args.split)}\n")
    print(
        "#### mAP50-95 per condition, car/bus/truck with vans ignored\n\n"
        f"{condition_table(args.names, args.split, '_car_bus_truck')}\n"
    )
    if args.runs:
        print(f"#### Training\n\n{training_table(args.runs)}\n")
    if args.latency:
        print(f"#### Latency\n\n{latency_table(args.latency)}")


if __name__ == "__main__":
    main()
