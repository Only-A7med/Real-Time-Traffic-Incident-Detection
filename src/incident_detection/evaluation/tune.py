"""Tune event thresholds on the tuning videos only.

For each rule, a small grid over the parameters that matter most for it is replayed on
the cached tracks of the tuning split. The setting with the best F1 wins; between equal
F1 scores, the one that changes fewest parameters from the starting values. Held-out
videos are never read here.

Example:
    python -m incident_detection.evaluation.tune --out configs/events.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import yaml

from incident_detection.config import data_root
from incident_detection.evaluation.events import evaluate, load_labels, load_videos
from incident_detection.events.accident import AccidentSettings
from incident_detection.events.congestion import CongestionSettings
from incident_detection.events.engine import load_thresholds
from incident_detection.events.stopped import StoppedVehicleSettings
from incident_detection.events.wrong_way import WrongWaySettings

REPO_ROOT = Path(__file__).resolve().parents[3]

GRIDS: dict[str, dict[str, list[float]]] = {
    "stopped_vehicle": {"max_speed": [0.05, 0.1, 0.15], "min_duration_s": [5.0, 8.0, 10.0]},
    "wrong_way": {"max_cosine": [-0.3, -0.5, -0.7], "min_duration_s": [1.0, 2.0, 3.0]},
    # A first pass over min_box_height 0.0-0.06, moving_window_s 0.5-1.0, queue_radius 5-8
    # and collision_iou 0.05-0.1 peaked at its edge with collision_iou 0.05; this second
    # pass continues past that edge.
    "accident": {
        "min_box_height": [0.06, 0.08, 0.1],
        "moving_window_s": [1.0, 1.5],
        "queue_radius": [8.0, 12.0],
        "collision_iou": [0.05],
    },
    "congestion": {"max_mean_speed": [0.2, 0.3, 0.4], "debounce_s": [10.0, 15.0]},
}
DEFAULTS = {
    "stopped_vehicle": asdict(StoppedVehicleSettings()),
    "wrong_way": asdict(WrongWaySettings()),
    "accident": asdict(AccidentSettings()),
    "congestion": asdict(CongestionSettings()),
}


def f1(type_score: dict) -> float:
    precision, recall = type_score["precision"], type_score["recall"]
    if not precision or not recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def changes(rule: str, setting: dict[str, float]) -> int:
    return sum(1 for k, v in setting.items() if v != DEFAULTS[rule][k])


def score_setting(rule: str, setting: dict[str, float], entries, labels, cache_dir: Path) -> dict:
    result, _ = evaluate(entries, labels, cache_dir, {rule: setting}, enabled=(rule,))
    type_score = result["per_type"][rule]
    return {"setting": setting, "f1": round(f1(type_score), 4), **type_score}


def tune_rule(
    rule: str, entries, labels, cache_dir: Path, workers: int = 1
) -> tuple[dict[str, float], list]:
    grid = GRIDS[rule]
    settings = [dict(zip(grid, v, strict=True)) for v in itertools.product(*grid.values())]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            futures = [
                pool.submit(score_setting, rule, s, entries, labels, cache_dir) for s in settings
            ]
            rows = [f.result() for f in futures]
    else:
        rows = [score_setting(rule, s, entries, labels, cache_dir) for s in settings]
    for row in rows:
        print(rule, row["setting"], f"F1 {row['f1']:.3f}", flush=True)
    best = max(rows, key=lambda r: (r["f1"], -changes(rule, r["setting"])))
    return best["setting"], rows


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Tune event thresholds on the tuning split.")
    parser.add_argument("--cache-dir", type=Path, default=root / "eval" / "events" / "tracks")
    parser.add_argument("--rules", nargs="+", default=list(GRIDS))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "configs" / "events.yaml")
    parser.add_argument("--report", type=Path, default=root / "eval" / "events" / "tuning.json")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    entries = [e for e in load_videos() if e.split == "tuning"]
    labels = load_labels()
    # Rules not tuned in this run keep their current values and report entries.
    chosen = {r: v for r, v in load_thresholds(args.out).items() if r not in args.rules}
    report = {}
    if args.report.is_file():
        previous = json.loads(args.report.read_text(encoding="utf-8"))
        report = {r: v for r, v in previous.items() if r not in args.rules}
    for rule in args.rules:
        setting, rows = tune_rule(rule, entries, labels, args.cache_dir, args.workers)
        changed = {k: v for k, v in setting.items() if v != DEFAULTS[rule][k]}
        if changed:
            chosen[rule] = changed
        report[rule] = {"chosen": setting, "grid": rows}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    header = (
        "# Event thresholds tuned on the tuning videos (python -m "
        "incident_detection.evaluation.tune).\n# Only values that differ from the rule "
        "defaults are listed.\n"
    )
    body = yaml.safe_dump({"thresholds": chosen}, sort_keys=False, default_flow_style=False)
    args.out.write_text(header + body, encoding="utf-8")
    print(json.dumps({"thresholds": chosen}, indent=2))


if __name__ == "__main__":
    main()
