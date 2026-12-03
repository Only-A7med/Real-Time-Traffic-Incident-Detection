"""Download the CADP accident videos that the dataset authors host on Google Drive.

Only the authors' own uploads are fetched (their Drive folder linked from the CADP
release README); nothing is downloaded from YouTube. The terms are non-commercial
research use. Files already present with a non-zero size are skipped, so the script can
be rerun until everything is there.

Example:
    python scripts/data/download_cadp.py --out ~/traffic-data/raw/cadp/videos
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gdown

# The "forth_investigation" folder of the authors' CADP Drive: one MP4 per source video.
VIDEO_FOLDER_ID = "1Y1h7apbfYd7nNWuKZVPj7lov5YONC1aJ"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="download at most this many")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    out: Path = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    listing = gdown.download_folder(id=VIDEO_FOLDER_ID, skip_download=True, quiet=True)
    videos = [f for f in listing if f.path.endswith(".mp4")]
    (out / "listing.json").write_text(
        json.dumps([{"id": f.id, "name": Path(f.path).name} for f in videos], indent=1),
        encoding="utf-8",
    )
    if args.limit:
        videos = videos[: args.limit]
    print(f"{len(videos)} videos listed", flush=True)

    failed = []
    for i, video in enumerate(videos, start=1):
        target = out / Path(video.path).name
        if target.is_file() and target.stat().st_size > 0:
            continue
        for attempt in range(1, args.retries + 1):
            try:
                gdown.download(id=video.id, output=str(target), quiet=True)
                if target.is_file() and target.stat().st_size > 0:
                    break
            except Exception as error:  # Drive quota and network errors are transient
                print(f"{target.name}: attempt {attempt} failed: {error}", flush=True)
                time.sleep(10 * attempt)
        else:
            failed.append(target.name)
        print(f"[{i}/{len(videos)}] {target.name}", flush=True)
    total = sum(p.stat().st_size for p in out.glob("*.mp4"))
    print(f"done: {len(list(out.glob('*.mp4')))} files, {total / 1e9:.2f} GB, failed {failed}")


if __name__ == "__main__":
    main()
