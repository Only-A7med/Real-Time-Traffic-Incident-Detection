"""Turn UA-DETRAC test sequences into 25 fps MP4 videos for the pipeline and event work.

Frames are taken unmasked from the archive, since the live pipeline sees whole frames.
One video per sequence, because each sequence is a separate camera with its own scene
configuration.

Example:
    python -m incident_detection.data.videos --sequences MVI_40701 MVI_39761
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

import yaml

from incident_detection.config import data_root
from incident_detection.data.build import SPLIT_FILE, index_archive
from incident_detection.data.detrac import parse_sequence_xml

FPS = 25


def pick_sequences(test_xml: Path, test_sequences: list[str], count: int) -> list[str]:
    """Longest sequence of each weather condition first, then the next longest overall."""
    info = {}
    for name in test_sequences:
        annotation = parse_sequence_xml(test_xml / f"{name}.xml")
        info[name] = (annotation.weather, len(annotation.frames))
    by_length = sorted(info, key=lambda n: -info[n][1])
    chosen: list[str] = []
    for weather in sorted({w for w, _ in info.values()}):
        chosen.append(next(n for n in by_length if info[n][0] == weather))
    chosen.extend(n for n in by_length if n not in chosen)
    return sorted(chosen[:count])


def write_video(zip_path: Path, members: list[str], output: Path, ffmpeg: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        str(output),
    ]  # fmt: skip
    with zipfile.ZipFile(zip_path) as archive:
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        assert process.stdin is not None
        for member in members:
            process.stdin.write(archive.read(member))
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {output}")


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Build test videos from UA-DETRAC sequences.")
    parser.add_argument("--zip", type=Path, default=root / "raw" / "UA-DETRAC.zip")
    parser.add_argument("--xml-root", type=Path, default=root / "raw" / "detrac_annos" / "xml")
    parser.add_argument("--out", type=Path, default=root / "videos")
    parser.add_argument("--sequences", nargs="*", help="default: 5 test sequences")
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH")
    with SPLIT_FILE.open(encoding="utf-8") as handle:
        test_sequences = yaml.safe_load(handle)["splits"]["test"]
    test_xml = args.xml_root / "DETRAC-Test-Annotations-XML"
    sequences = args.sequences or pick_sequences(test_xml, test_sequences, args.count)
    archive = index_archive(args.zip)
    for sequence in sequences:
        frames = archive[sequence]
        members = [frames[n] for n in sorted(frames)]
        output = args.out / f"{sequence}.mp4"
        write_video(args.zip, members, output, ffmpeg)
        print(f"{output}: {len(members)} frames, {len(members) / FPS:.1f} s")


if __name__ == "__main__":
    main()
