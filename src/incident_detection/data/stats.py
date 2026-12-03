"""Dataset statistics for the converted YOLO dataset.

Writes figures to ``docs/figures/`` and a Markdown table to ``docs/figures/dataset_stats.md``
so the numbers in ``docs/DATA.md`` always come from the built dataset.

Example:
    python -m incident_detection.data.stats
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from incident_detection.config import data_root
from incident_detection.data.detrac import CLASS_NAMES

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLITS = ["train", "val", "test"]


def load_boxes(dataset: Path, metadata: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for image, split, weather, width, height in metadata[
        ["image", "split", "weather", "width", "height"]
    ].itertuples(index=False):
        label = dataset / image.replace("images/", "labels/", 1).rsplit(".", 1)[0]
        text = Path(f"{label}.txt").read_text(encoding="utf-8")
        for line in text.splitlines():
            class_id, _, _, w, h = line.split()
            rows.append(
                {
                    "split": split,
                    "weather": weather,
                    "class": CLASS_NAMES[int(class_id)],
                    "width_px": float(w) * width,
                    "height_px": float(h) * height,
                }
            )
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def summarise(dataset: Path, figures: Path) -> str:
    metadata = pd.read_csv(dataset / "metadata.csv")
    boxes = load_boxes(dataset, metadata)
    figures.mkdir(parents=True, exist_ok=True)

    overview = []
    for split in SPLITS:
        meta = metadata[metadata["split"] == split]
        split_boxes = boxes[boxes["split"] == split]
        row = {
            "split": split,
            "sequences": meta["sequence"].nunique(),
            "images": len(meta),
            "boxes": len(split_boxes),
        }
        for name in CLASS_NAMES:
            row[name] = int((split_boxes["class"] == name).sum())
        row["dropped (ignore)"] = int(meta["dropped_boxes"].sum())
        overview.append(row)
    overview_df = pd.DataFrame(overview)

    conditions = (
        metadata.drop_duplicates("sequence")
        .pivot_table(index="split", columns="weather", values="sequence", aggfunc="count")
        .reindex(SPLITS)
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    images_by_condition = (
        metadata.pivot_table(index="split", columns="weather", values="image", aggfunc="count")
        .reindex(SPLITS)
        .fillna(0)
        .astype(int)
        .reset_index()
    )

    quantiles = (
        boxes.groupby("split")["height_px"]
        .describe(percentiles=[0.1, 0.5, 0.9])[["10%", "50%", "90%", "max"]]
        .reindex(SPLITS)
        .round(1)
        .reset_index()
    )
    small = boxes.assign(small=boxes["height_px"] < 32).groupby("split")["small"].mean()
    quantiles["share < 32 px"] = [f"{small.get(s, 0) * 100:.1f}%" for s in SPLITS]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split in SPLITS:
        heights = boxes.loc[boxes["split"] == split, "height_px"]
        axes[0].hist(heights, bins=60, range=(0, 300), histtype="step", density=True, label=split)
    axes[0].set_xlabel("box height (pixels, 960x540 frame)")
    axes[0].set_ylabel("density")
    axes[0].set_title("Box height distribution")
    axes[0].legend()
    counts = overview_df.set_index("split")[list(CLASS_NAMES)]
    (counts.T / counts.sum(axis=1)).plot.bar(ax=axes[1], rot=0)
    axes[1].set_ylabel("share of boxes")
    axes[1].set_title("Class share per split")
    fig.tight_layout()
    fig.savefig(figures / "dataset_stats.png", dpi=120)
    plt.close(fig)

    report = "\n\n".join(
        [
            "### Images and boxes per split and class\n\n" + markdown_table(overview_df),
            "### Sequences per weather condition\n\n" + markdown_table(conditions),
            "### Images per weather condition\n\n" + markdown_table(images_by_condition),
            "### Box height in pixels\n\n" + markdown_table(quantiles),
            "![Dataset statistics](figures/dataset_stats.png)",
        ]
    )
    (figures / "dataset_stats.md").write_text(report + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset statistics.")
    parser.add_argument("--dataset", type=Path, default=data_root() / "datasets" / "detrac_yolo")
    parser.add_argument("--figures", type=Path, default=REPO_ROOT / "docs" / "figures")
    args = parser.parse_args()
    print(summarise(args.dataset, args.figures))


if __name__ == "__main__":
    main()
