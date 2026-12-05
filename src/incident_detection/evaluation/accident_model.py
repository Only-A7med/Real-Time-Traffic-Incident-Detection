"""Train the accident classifier on the tuning videos only.

1. ``features``: replay the cached tracks of every tuning video, and of the UA-DETRAC
   sequences listed in ``data/events/negatives.csv``, through the accident rule in
   recording mode. Every candidate the rule would score becomes a row, so training sees
   exactly what the running service sees. A row is positive when its vehicle overlaps the
   box of a labelled accident during the label's window; rows of vehicles that are only
   part of a labelled incident (stopped behind it, or at rest from the start of the shot)
   are left out, because they are neither crashes nor normal traffic.
2. ``train``: grouped cross-validation by video (both shots of one source video share a
   fold). For each fold a model is trained on the other folds and the real rule is replayed
   on the fold's videos at a range of thresholds and scored like the evaluation does. The
   threshold kept is the one with the highest pooled recall among those under
   ``--max-false-alarms`` per hour; then a final model is fitted on all tuning rows.

Held-out videos are never read here.

The negative sequences need their videos and cached tracks first (``negatives``): it
writes the videos from the UA-DETRAC archive, like ``data.videos``, and caches tracks
with the same detector and tracker as the event evaluation.

Example:
    python -m incident_detection.evaluation.accident_model negatives
    python -m incident_detection.evaluation.accident_model features
    python -m incident_detection.evaluation.accident_model train
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from incident_detection.config import data_root
from incident_detection.evaluation.events import (
    EVENTS_DIR,
    TOLERANCE_S,
    Label,
    VideoEntry,
    boxes_overlap,
    cache_path,
    cache_tracks,
    detrac_site,
    evaluate,
    grow_box,
    load_labels,
    load_videos,
    replayed,
    scene_for,
)
from incident_detection.events.accident import MODEL_FILE, AccidentRule, AccidentSettings
from incident_detection.events.accident_features import FEATURES
from incident_detection.events.engine import EventEngine, load_thresholds
from incident_detection.tracking.store import TrackStore

REPO_ROOT = Path(__file__).resolve().parents[3]
NEGATIVES_FILE = EVENTS_DIR / "negatives.csv"
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
CONFIRM_STEPS = (1, 2)
FOLDS = 5
SEED = 0
MODEL_PARAMS = {
    "max_depth": 3,
    "learning_rate": 0.05,
    "max_iter": 200,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "class_weight": "balanced",
    "random_state": SEED,
}


def heldout_sites(videos: list[VideoEntry]) -> set[str]:
    return {site for e in videos if e.split == "heldout" and (site := detrac_site(e.video))}


def negative_entries(root: Path, path: Path = NEGATIVES_FILE) -> list[VideoEntry]:
    """The negative sequences; one filmed at the site of a held-out video is refused, since
    training on that camera would leak into the held-out false alarm count."""
    with path.open(encoding="utf-8") as handle:
        sequences = [row["sequence"] for row in csv.DictReader(handle)]
    heldout = heldout_sites(load_videos())
    leaked = sorted(s for s in sequences if detrac_site(s) in heldout)
    if leaked:
        raise ValueError(f"negatives filmed at held-out sites: {', '.join(leaked)}")
    folder = root / "videos" / "negatives"
    return [VideoEntry(s, folder / f"{s}.mp4", None, "tuning", "detrac", False) for s in sequences]


def build_negatives(root: Path, cache_dir: Path, weights: Path, device: str) -> None:
    """Videos and cached tracks of the negative sequences, skipping what already exists."""
    entries = negative_entries(root)
    missing = [e.video for e in entries if not e.path.is_file()]
    if missing:
        command = [sys.executable, "-m", "incident_detection.data.videos"]
        command += ["--out", str(root / "videos" / "negatives"), "--sequences", *missing]
        subprocess.run(command, check=True)
    todo = [e for e in entries if not cache_path(cache_dir, e.video).is_file()]
    cache_tracks(todo, cache_dir, weights, device, "botsort_fixed", 0.1)


def training_entries(root: Path) -> list[VideoEntry]:
    tuning = [e for e in load_videos() if e.split == "tuning"]
    return tuning + negative_entries(root)


def group_of(video: str) -> str:
    """Shots cut from one source video belong together: ``cadp_x`` and ``cadp_x_b``."""
    return re.sub(r"_b$", "", re.sub(r"_rev$", "", video))


def row_label(video_labels: list[Label], t: float, box: tuple[float, ...]) -> int | None:
    """1 for a crashed vehicle, 0 for normal traffic, None for a vehicle that is part of
    a labelled incident without having caused it."""
    for label in video_labels:
        if not label.start_s - TOLERANCE_S <= t <= label.end_s + TOLERANCE_S:
            continue
        if label.box is not None and boxes_overlap(box, grow_box(label.box)):
            return 1 if label.event_type == "accident" else None
        area = label.region or label.box
        if area is not None and boxes_overlap(box, grow_box(area)):
            return None
    return 0


def video_rows(entry: VideoEntry, cache_dir: Path, labels: list[Label]) -> list[dict]:
    rows: list[dict] = []
    video_labels = [lab for lab in labels if lab.video == entry.video]

    def record(now, track, row, _partner):
        label = row_label(video_labels, now, track.box)
        if label is None:
            return
        rows.append(
            {"video": entry.video, "group": group_of(entry.video), "t": round(now, 2),
             "track": track.track_id, "label": label, **row}
        )  # fmt: skip

    cached = cache_path(cache_dir, entry.video)
    scene, _ = scene_for(entry, cached)
    rule = AccidentRule(AccidentSettings(), scorer=lambda m: np.zeros(len(m)), recorder=record)
    engine = EventEngine(scene, [rule])
    store = TrackStore()
    for timestamp, boxes in replayed(cached):
        engine.update(timestamp, store.update(timestamp, boxes))
    return rows


def build_features(entries: list[VideoEntry], cache_dir: Path, workers: int) -> pd.DataFrame:
    labels = load_labels()
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(video_rows, e, cache_dir, labels) for e in entries]
        rows = [r for f in futures for r in f.result()]
    return pd.DataFrame(rows)


def make_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**MODEL_PARAMS)


def save_model(model, path: Path, extra: dict) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, **extra}, path)


def assign_folds(groups: list[str], folds: int = FOLDS) -> dict[str, int]:
    """Groups shuffled with a fixed seed and dealt round-robin into folds."""
    order = sorted(set(groups))
    np.random.default_rng(SEED).shuffle(order)
    return {g: i % folds for i, g in enumerate(order)}


def fold_result(
    entries: list[VideoEntry], cache_dir: Path, model_path: Path, threshold: float, confirm: int
) -> dict:
    setting = {"model_path": str(model_path), "threshold": threshold, "confirm_steps": confirm}
    result, _ = evaluate(entries, load_labels(), cache_dir, {"accident": setting}, ("accident",))
    score = result["per_type"]["accident"]
    return {
        "threshold": threshold,
        "confirm_steps": confirm,
        "labels": score["labels"],
        "detected": score["detected"],
        "false_alarms": score["false_alarms"],
        "hours": result["hours"],
    }


def cross_validate(
    frame: pd.DataFrame, entries: list[VideoEntry], cache_dir: Path, workers: int, work: Path
) -> tuple[list[dict], dict]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    folds = assign_folds([group_of(e.video) for e in entries])
    frame = frame.assign(fold=frame["group"].map(folds))
    out_of_fold = np.zeros(len(frame))
    jobs = []
    with ProcessPoolExecutor(workers) as pool:
        for k in range(FOLDS):
            train = frame[frame["fold"] != k]
            test = frame["fold"] == k
            model = make_model().fit(train[list(FEATURES)].to_numpy(), train["label"].to_numpy())
            if test.any():
                features = frame.loc[test, list(FEATURES)].to_numpy()
                out_of_fold[test.to_numpy()] = model.predict_proba(features)[:, 1]
            path = work / f"fold{k}.joblib"
            save_model(model, path, {})
            fold_entries = [e for e in entries if folds[group_of(e.video)] == k]
            for threshold, confirm in itertools.product(THRESHOLDS, CONFIRM_STEPS):
                job = pool.submit(fold_result, fold_entries, cache_dir, path, threshold, confirm)
                jobs.append((k, job))
        per_fold = [{"fold": k, **job.result()} for k, job in jobs]
    pooled = []
    for threshold, confirm in itertools.product(THRESHOLDS, CONFIRM_STEPS):
        rows = [
            r for r in per_fold if r["threshold"] == threshold and r["confirm_steps"] == confirm
        ]
        labels = sum(r["labels"] for r in rows)
        detected = sum(r["detected"] for r in rows)
        false_alarms = sum(r["false_alarms"] for r in rows)
        hours = sum(r["hours"] for r in rows)
        pooled.append(
            {
                "threshold": threshold,
                "confirm_steps": confirm,
                "labels": labels,
                "detected": detected,
                "recall": round(detected / labels, 3) if labels else None,
                "false_alarms": false_alarms,
                "false_alarms_per_hour": round(false_alarms / hours, 2) if hours else None,
                "hours": round(hours, 3),
            }
        )
    rows_summary = {
        "rows": int(len(frame)),
        "positives": int(frame["label"].sum()),
        "out_of_fold_auc": round(float(roc_auc_score(frame["label"], out_of_fold)), 3),
        "out_of_fold_average_precision": round(
            float(average_precision_score(frame["label"], out_of_fold)), 3
        ),
    }
    return pooled, {"per_fold": per_fold, **rows_summary}


def choose_threshold(pooled: list[dict], max_false_alarms: float) -> dict:
    """Highest recall under the false alarm limit, then fewest false alarms. With no
    setting under the limit, the one with the fewest false alarms per hour."""
    allowed = [r for r in pooled if r["false_alarms_per_hour"] <= max_false_alarms]
    if allowed:
        return max(allowed, key=lambda r: (r["recall"] or 0.0, -r["false_alarms_per_hour"]))
    return min(pooled, key=lambda r: (r["false_alarms_per_hour"], -(r["recall"] or 0.0)))


def write_threshold(path: Path, threshold: float, confirm: int = 1) -> None:
    content = {}
    if path.is_file():
        content = load_thresholds(path)
    # Other accident settings in the file are kept; only the two selected here change.
    accident = dict(content.get("accident", {}))
    accident["threshold"] = threshold
    accident.pop("confirm_steps", None)
    if confirm != 1:
        accident["confirm_steps"] = confirm
    content["accident"] = accident
    header = (
        "# Event thresholds selected on the tuning videos only: the accident threshold by\n"
        "# python -m incident_detection.evaluation.accident_model train, the others by\n"
        "# python -m incident_detection.evaluation.tune. Only values that differ from the\n"
        "# rule defaults are listed.\n"
    )
    body = yaml.safe_dump({"thresholds": content}, sort_keys=False, default_flow_style=False)
    path.write_text(header + body, encoding="utf-8", newline="\n")


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Train the accident classifier.")
    parser.add_argument("command", choices=["negatives", "features", "train"])
    parser.add_argument("--cache-dir", type=Path, default=root / "eval" / "events" / "tracks")
    parser.add_argument("--table", type=Path, default=root / "eval" / "accident" / "rows.csv")
    parser.add_argument("--report", type=Path, default=root / "eval" / "accident" / "train.json")
    parser.add_argument("--model", type=Path, default=root / MODEL_FILE)
    parser.add_argument("--thresholds", type=Path, default=REPO_ROOT / "configs" / "events.yaml")
    parser.add_argument("--max-false-alarms", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--weights", type=Path, default=root / "models" / "detector.pt")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    if args.command == "negatives":
        build_negatives(root, args.cache_dir, args.weights, args.device)
        return

    entries = training_entries(root)
    if args.command == "features":
        frame = build_features(entries, args.cache_dir, args.workers)
        args.table.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.table, index=False)
        print(f"{len(frame)} rows, {int(frame['label'].sum())} positive, "
              f"{frame['video'].nunique()} videos -> {args.table}")  # fmt: skip
        return

    frame = pd.read_csv(args.table)
    with tempfile.TemporaryDirectory() as work:
        pooled, details = cross_validate(frame, entries, args.cache_dir, args.workers, Path(work))
    chosen = choose_threshold(pooled, args.max_false_alarms)
    model = make_model().fit(frame[list(FEATURES)].to_numpy(), frame["label"].to_numpy())
    extra = {
        "threshold": chosen["threshold"],
        "confirm_steps": chosen["confirm_steps"],
        "params": MODEL_PARAMS,
        "videos": sorted(frame["video"].unique().tolist()),
        "rows": int(len(frame)),
        "positives": int(frame["label"].sum()),
    }
    save_model(model, args.model, extra)
    write_threshold(args.thresholds, chosen["threshold"], chosen["confirm_steps"])
    report = {
        "chosen": chosen,
        "max_false_alarms_per_hour": args.max_false_alarms,
        "pooled": pooled,
        "params": MODEL_PARAMS,
        **details,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_fold"}, indent=2))


if __name__ == "__main__":
    main()
