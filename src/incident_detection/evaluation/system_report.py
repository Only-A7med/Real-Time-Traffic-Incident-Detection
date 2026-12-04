"""Markdown tables for the tracking, event and runtime sections of docs/RESULTS.md,
built from the saved result files.

Example:
    python -m incident_detection.evaluation.system_report \\
        --tracking eval/tracking/tracking_results.json \\
        --events eval/events/heldout.json --runtime eval/runtime/benchmark.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from incident_detection.events.base import EVENT_TYPES


def _value(value: object, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def tracking_table(results: dict) -> str:
    lines = [
        "| tracker | MOTA | IDF1 | HOTA | DetA | AssA | ID switches | tracker ms per frame |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r['MOTA']:.3f} | {r['IDF1']:.3f} | {r['HOTA']:.3f} | "
            f"{r['DetA']:.3f} | {r['AssA']:.3f} | {r['ID switches']} | "
            f"{r['tracker ms per frame']:.2f} |"
        )
    return "\n".join(lines)


def event_table(result: dict) -> str:
    lines = [
        "| event | labelled | detected | missed | false alarms | precision | recall | "
        "false alarms per hour | median delay (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for event_type in EVENT_TYPES:
        s = result["per_type"][event_type]
        lines.append(
            f"| {event_type.replace('_', ' ')} | {s['labels']} | {s['detected']} | "
            f"{s['missed']} | {s['false_alarms']} | {_value(s['precision'], 2)} | "
            f"{_value(s['recall'], 2)} | {_value(s['false_alarms_per_hour'], 1)} | "
            f"{_value(s['median_delay_s'], 1)} |"
        )
    return "\n".join(lines)


def runtime_table(benchmark: dict) -> str:
    lines = [
        "| backend | image size | test mAP50-95 (vehicle) | test mAP50-95 (4 classes) | "
        "detector mean (ms) | p95 (ms) | end-to-end FPS at 960x540 | real time (>= 20 FPS) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in benchmark["rows"].values():
        lines.append(
            f"| {row['backend']} | {row['image_size']} | "
            f"{_value(row.get('map50_95_vehicle'))} | {_value(row.get('map50_95'))} | "
            f"{row['latency_ms_mean']:.1f} | {row['latency_ms_p95']:.1f} | "
            f"{row['e2e_fps']:.1f} | {'yes' if row['meets_target'] else 'no'} |"
        )
    return "\n".join(lines)


def stage_table(benchmark: dict, key: str) -> str:
    row = benchmark["rows"][key]
    stages = row["e2e_stage_ms"]
    lines = ["| stage | mean ms per frame |", "|---|---|"]
    lines += [f"| {stage} | {ms:.1f} |" for stage, ms in stages.items()]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print tracking, event and runtime tables.")
    parser.add_argument("--tracking", type=Path)
    parser.add_argument("--events", type=Path, nargs="*", default=[])
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--stages", help="benchmark row key for the per-stage table")
    args = parser.parse_args()
    if args.tracking:
        results = json.loads(args.tracking.read_text(encoding="utf-8"))
        print(f"#### Tracking\n\n{tracking_table(results)}\n")
    for path in args.events:
        result = json.loads(path.read_text(encoding="utf-8"))
        print(f"#### Events: {path.stem} ({result['videos']} videos, {result['hours']} h)\n")
        print(f"{event_table(result)}\n")
    if args.runtime:
        benchmark = json.loads(args.runtime.read_text(encoding="utf-8"))
        print(f"#### Runtime ({benchmark['machine']['cpu']})\n\n{runtime_table(benchmark)}\n")
        if args.stages:
            print(f"#### Stages: {args.stages}\n\n{stage_table(benchmark, args.stages)}\n")


if __name__ == "__main__":
    main()
